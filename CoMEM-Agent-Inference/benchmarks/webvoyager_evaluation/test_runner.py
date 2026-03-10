"""Test runner for the GUI Agent"""
import argparse
import json
import logging
import os
import pickle
import re
from pathlib import Path
import base64
import io
from typing import List

from browser_env import (
    Action,
    ActionTypes,
    ScriptBrowserEnv,
    StateInfo,
    Trajectory,
    create_stop_action,
)
from browser_env.actions import is_equivalent
from browser_env.helper_functions import (
    RenderHelper,
    get_action_description,
)
from .evaluator import LLMEvaluator
from utils.early_stop import early_stop
"""Test runner for the GUI Agent"""
import argparse
import json
import logging
import os
import pickle
import re
from pathlib import Path
import base64
import io
import time

from browser_env import (
    ActionTypes,
    ScriptBrowserEnv,
    StateInfo,
    Trajectory,
    create_stop_action,
)
from browser_env.helper_functions import (
    RenderHelper,
    get_action_description,
)
from utils.early_stop import early_stop
from utils.help_functions import save_scores_to_json
from agent.llm_config import load_tool_llm
from memory.reasoning_bank import ReasoningBank, distill_multimodal_reasoning_items


class TestRunner:
    """Handles the main test execution loop"""
    
    def __init__(self, args: argparse.Namespace, agent):
        self.args = args
        self.agent = agent
        self.logger = logging.getLogger("logger")
        # Initialize environment
        self.env = ScriptBrowserEnv(
            headless=True,
            slow_mo=args.slow_mo,
            viewport_size={
                "width": args.viewport_width,
                "height": args.viewport_height,
            },
            save_trace_enabled=args.save_trace_enabled,
            sleep_after_execution=args.sleep_after_execution,
            args=args,  # Pass args to the environment
        )
        # IMPORTANT: do not hardcode a tool model here.
        # This model is used by the environment to judge whether an action changed the page
        # (image comparison) and by the WebVoyager evaluator. It must match whatever server
        # the user actually has running (e.g., qwen3-vl on :8007).
        self.evaluate_model = load_tool_llm(self.args)
        self.evaluator = LLMEvaluator(vllm_client=self.evaluate_model)

    def _iter_usage_models(self):
        """Yield unique model instances that can expose token usage."""
        candidates = [
            ("agent_llm", getattr(self.agent, "llm", None)),
            ("agent_tool_llm", getattr(self.agent, "tool_llm", None)),
            ("evaluate_llm", getattr(self, "evaluate_model", None)),
            ("grounding_llm", getattr(self.args, "grounding_model", None)),
        ]
        seen = set()
        for source_name, model in candidates:
            if model is None:
                continue
            model_id = id(model)
            if model_id in seen:
                continue
            seen.add(model_id)
            yield source_name, model

    def _reset_task_token_usage(self):
        """Reset per-task token counters on all usage-aware models."""
        for _, model in self._iter_usage_models():
            reset_fn = getattr(model, "reset_usage_counters", None)
            if callable(reset_fn):
                reset_fn()

    def _log_task_token_usage(self, config_file: str):
        """Log per-task token usage totals (all model calls in this task)."""
        aggregate = {
            "calls_total": 0,
            "calls_with_usage": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
            "reasoning_tokens": 0,
        }
        has_usage_source = False

        for source_name, model in self._iter_usage_models():
            get_fn = getattr(model, "get_usage_counters", None)
            if not callable(get_fn):
                continue
            counters = get_fn() or {}
            has_usage_source = True

            model_name = getattr(model, "model_name", "unknown")
            server_url = getattr(model, "server_url", "local_transformers")
            self.logger.info(
                "[TokenUsage][TaskSource] "
                f"config={config_file} source={source_name} model={model_name} server={server_url} "
                f"calls_total={int(counters.get('calls_total', 0))} "
                f"calls_with_usage={int(counters.get('calls_with_usage', 0))} "
                f"prompt_tokens={int(counters.get('prompt_tokens', 0))} "
                f"completion_tokens={int(counters.get('completion_tokens', 0))} "
                f"total_tokens={int(counters.get('total_tokens', 0))} "
                f"cache_read_tokens={int(counters.get('cache_read_tokens', 0))} "
                f"cache_write_tokens={int(counters.get('cache_write_tokens', 0))} "
                f"reasoning_tokens={int(counters.get('reasoning_tokens', 0))}"
            )

            for key in aggregate:
                aggregate[key] += int(counters.get(key, 0))

        if has_usage_source:
            self.logger.info(
                "[TokenUsage][TaskTotal] "
                f"config={config_file} "
                f"calls_total={aggregate['calls_total']} "
                f"calls_with_usage={aggregate['calls_with_usage']} "
                f"prompt_tokens={aggregate['prompt_tokens']} "
                f"completion_tokens={aggregate['completion_tokens']} "
                f"total_tokens={aggregate['total_tokens']} "
                f"cache_read_tokens={aggregate['cache_read_tokens']} "
                f"cache_write_tokens={aggregate['cache_write_tokens']} "
                f"reasoning_tokens={aggregate['reasoning_tokens']}"
            )
        
    def run(self, config_file_list: list[str]):
        """Run the main test loop"""
        # Process each config file
        for config_file in config_file_list:
            self._process_config_file(config_file)
        # Close environment
        self.env.close()
    
    def _process_config_file(self, config_file: str):
        """Process a single config file"""

        render_helper = RenderHelper(config_file, self.args.result_dir)

        # Get intent and task info
        with open(config_file) as f:
            _c = json.load(f)
            intent = _c["intent"]    
            task_id = _c["task_id"]
            if "site" in _c:
                site = _c["site"]
            elif "sites" in _c:
                sites = _c["sites"]
                if not isinstance(sites, list):
                    raise TypeError(f"Expected 'sites' to be a list, got {type(sites)}")
                if len(sites) != 1:
                    raise ValueError(f"Expected 'sites' to have length 1, got {len(sites)}: {sites}")
                if not isinstance(sites[0], str):
                    raise TypeError(f"Expected 'sites[0]' to be a str, got {type(sites[0])}")
                site = sites[0]
            else:
                raise KeyError("Config must contain either 'site' (webvoyager) or 'sites' (mind2web).")
        
        episode_id = f"{site}_{task_id}"

        numbers = re.findall(r'\d+', config_file)
        self.args.task_cnt = int(numbers[0]) if numbers else None
        self.args.hop_cnt = 0
        
        self.logger.info(f"[Config file]: {config_file}")
        self.logger.info(f"[Intent]: {intent}")
        
        self.agent.reset(config_file)
        self._reset_task_token_usage()
        self.agent.current_step = 0
        trajectory: Trajectory = []
        
        # Environment reset
        obs, info = self.env.reset(
            options={"config_file": config_file}, 
        )
        current_url = info["page"].url
        state_info: StateInfo = {"observation": obs, "info": info, "current_url": current_url}
        trajectory.append(state_info)
        print("CURRENT: ", current_url)
        # if 'about:blank' in current_url or info["is_blocked"]:
        #     self.logger.info(f"[Result] (Cannot navigate to {_c['start_url']}) {config_file}")
        #     return
        terminated = False
        meta_data = {"action_history": [],
                     "response_history": [],
                     "clean_intent": intent}  # Store original intent before pollution
        
        print("config_file: ", config_file)
        
        # Information accumulation storage
        sub_query_answers = []
        
        # Start conversation for this task if training data collection is enabled
        if hasattr(self.agent, 'training_collector') and self.agent.training_collector:
            collector = self.agent.training_collector
            if collector and collector.enabled:
                # Create conversation ID from task info
                conversation_id = f"{site}_{config_file.split('/')[-1].split('.')[0]}".replace(' ', '_')
                collector.start_conversation(
                    conversation_id=conversation_id,
                    task_description=intent
                )
                self.logger.info(f"Started conversation collection for task: {conversation_id}")
        
        if self.args.subtask:
            # Implement subtask decomposition with LLM
            intent_list = self._decompose_task_into_subtasks(intent)
            self.logger.info(f"Task decomposed into {len(intent_list)} subtasks")
        else:
            intent_list = [intent]

        # Process each sub-query sequentially
        for sub_query_idx, current_intent in enumerate(intent_list):
            current_intent += "Once you find the result, please directly yield a stop action, and give a brief explanation in your answer!"
            # Enhance current intent with previous subtask results if available
            if self.args.subtask and sub_query_idx > 0 and sub_query_answers:
                enhanced_intent = self._enhance_intent_with_previous_results(
                    current_intent, sub_query_answers, sub_query_idx
                )
                self.logger.info(f"[Subtask {sub_query_idx + 1}] Enhanced intent with previous results")
            else:
                enhanced_intent = current_intent
            
            # Reset environment for each sub-query if not the first one
            if sub_query_idx > 0:
                self.logger.info(f"[Sub-query {sub_query_idx + 1}] Resetting environment for new sub-query")
                obs, info = self.env.reset(options={"config_file": config_file})
                current_url = info["page"].url
                state_info: StateInfo = {"observation": obs, "info": info, "current_url": current_url}
                # Clear trajectory and start fresh for new sub-query
                trajectory = [state_info]
                meta_data = {"action_history": [],
                             "page": self.env.page,
                             "clean_intent": intent_list[sub_query_idx]}  # Store clean intent for this subtask
                print("CURRENT: ", current_url)
            
            # Process current sub-query
            while True:
                current_url = current_url.lower()

                early_stop_flag, stop_info = early_stop(
                    trajectory, self.args.max_steps, {
                        "parsing_failure": self.args.parsing_failure_th,
                        "repeating_action": self.args.repeating_action_failure_th,
                    }
                )

                if early_stop_flag:
                    action = create_stop_action(f"Early stop: {stop_info}")
                else:
                    def gen_action(intent, meta):
                        action, meta =  self.agent.next_action_custom(
                            trajectory,
                            intent,
                            meta_data=meta,
                        )
                        return action, meta
                    if 'error_message' in meta_data:
                        enhanced_intent += f" The error message from the previous action is: {meta_data['error_message']}, please try another action."
                    action, meta_data = gen_action(enhanced_intent, meta_data)
                        
                trajectory.append(action)
                
                action_str = get_action_description(action)
                try:
                    render_helper.render(
                        action, state_info, meta_data, self.args.render_screenshot
                    )
                except Exception as e:
                    self.logger.error(f"Error rendering screenshot: {e}")
                    pass
                meta_data["action_history"].append(action_str)
                meta_data["page"] = self.env.page

                if isinstance(action, list):
                    last_action_type = action[-1]["action_type"]
                else:
                    last_action_type = action["action_type"]
                if last_action_type in [ActionTypes.STOP, 'finished']:
                    self.logger.info(f"[Sub-query {sub_query_idx + 1}] Completed")
                    
                    # Store the subtask answer if using subtask decomposition
                    if self.args.subtask:
                        # Extract the answer from the stop action
                        if isinstance(action, list):
                            answer = action[-1].get('answer', '')
                        else:
                            answer = action.get('answer', '')
                        
                        # Store the subtask intent and answer
                        sub_query_answers.append((enhanced_intent, answer))
                        self.logger.info(f"[Subtask {sub_query_idx + 1}] Answer stored: {answer[:100]}...")
                    
                    break
                try:
                    done = False
                    terminated = False
                    max_retries = 3
                    for i in range(max_retries):
                        obs, reasoning, terminated, done, info, current_url = self.env.step(action, observation=obs, old_info=info, tool_llm=self.evaluate_model)
                        if done:
                            break
                        time.sleep(0.1)
                    if not done:
                        meta_data['error_message'] = reasoning
                except Exception as e:
                    self.logger.error(f"Error in step: {e}")
                    terminated = False
                    done = False
                    # Use the last known values from trajectory if available
                    if trajectory and len(trajectory) > 0:
                        last_state = trajectory[-1]
                        if isinstance(last_state, dict):
                            if 'observation' in last_state:
                                obs = last_state['observation']
                            if 'info' in last_state:
                                info = last_state['info']
                                if 'page' in info and hasattr(info['page'], 'url'):
                                    current_url = info['page'].url
                # observation, 0.0, done, truncated, info
                print("CURRENT: ", current_url)

                state_info = {"observation": obs, "info": info}
                trajectory.append(state_info)

                if terminated:
                    # add a action place holder
                    trajectory.append(create_stop_action(""))
                    self.logger.info(f"[Sub-query {sub_query_idx + 1}] Terminated")
                    
                    # Store the subtask answer if using subtask decomposition
                    if self.args.subtask:
                        sub_query_answers.append((enhanced_intent, "Task terminated without completion"))
                        self.logger.info(f"[Subtask {sub_query_idx + 1}] Terminated without completion")
                    
                    break
                
        try:
            score, answer_text, ori_answer = self.evaluator(config_file, self.args.result_dir)
        except Exception as e:
            self.logger.error(f"Error in evaluator: {e}")
            score, answer_text, ori_answer = 0.0, "Error in evaluator", "Error in evaluator"
        
        last_action = trajectory[-1]
        pred = last_action.get("answer", "")
        reasoning = last_action.get("reasoning", "")
        self.logger.info(f"[Result] Predicted answer: {pred}\nReasoning: {reasoning}")
        
        # self.metrics_dict[config_file] = {
        #         "config": config_file,
        #         "success": score,
        #     }
        # self.trajSuccess[config_file] = score

        result = "PASS" if score==1 else "FAIL"
        self.logger.info(f"[Result] ({result}) {config_file}")
        self._log_task_token_usage(config_file)
        
        render_helper.close()
        
        # End-of-episode distillation into Reasoning Bank (optional)
        try:
            if getattr(self.args, 'use_reasoning_bank', False):
                is_success = bool(score == 1.0)
                
                # Get trajectory from training collector if available
                trajectory_obj = None
                if hasattr(self.agent, 'training_collector') and self.agent.training_collector:
                    collector = self.agent.training_collector
                    if collector and collector.enabled and hasattr(collector, 'conversation_history'):
                        # Build trajectory object from collector data
                        trajectory_obj = {
                            'task_description': intent,
                            'rounds': collector.conversation_history
                        }
                
                # Load bank and distill
                bank = ReasoningBank(
                    bank_path=getattr(self.args, 'reasoning_bank_path', 'memory/reasoning_bank.jsonl'),
                    index_base_path=getattr(self.args, 'reasoning_index_base', 'memory_index/reasoning_bank_text'),
                    use_multimodal=getattr(self.args, 'reasoning_bank_multimodal', False)
                )
                prompts_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "agent", "prompts")
                if not os.path.exists(prompts_dir):
                    # fallback relative to project root
                    prompts_dir = "agent/prompts"
                
                items = []
                # Use multimodal distillation if trajectory object is available
                if trajectory_obj and getattr(self.args, 'reasoning_bank_multimodal', False):
                    self.logger.info("[ReasoningBank] Using multimodal distillation")
                    items = distill_multimodal_reasoning_items(
                        tool_llm=self.evaluate_model,
                        prompts_dir=prompts_dir,
                        trajectory_obj=trajectory_obj,
                        is_success=is_success,
                        dataset="webvoyager",
                        domain=site,
                        task_id=str(task_id),
                        source_path=config_file,
                        max_items=2,
                        use_visual_stage1=True
                    )
                else:
                    # Fallback to text-only distillation
                    self.logger.info("[ReasoningBank] Using text-only distillation (no trajectory object)")
                    response_history = meta_data.get('response_history', [])
                    if isinstance(response_history, list) and response_history:
                        parts = [str(resp)[:400] for resp in response_history[:30] if resp]
                        trajectory_text = "\n---\n".join(parts)
                    else:
                        trajectory_text = ""
                    
                    from memory.reasoning_bank import distill_reasoning_items
                    items = distill_reasoning_items(
                        tool_llm=self.evaluate_model,
                        prompts_dir=prompts_dir,
                        is_success=is_success,
                        query=intent,
                        trajectory_text=trajectory_text,
                        dataset="webvoyager",
                        domain=site,
                        task_id=str(task_id),
                        source_path=config_file,
                        max_items=3
                    )
                
                if items:
                    # Log distilled items summary before writing
                    try:
                        if 'key_takeaway' in items[0]:
                            takeaways = [it.get("key_takeaway", "")[:80] for it in items]
                            self.logger.info(f"[ReasoningBank] distilled {len(items)} multimodal items "
                                             f"(label={'success' if is_success else 'failure'}) "
                                             f"for task_id={task_id}: {takeaways}")
                        else:
                            titles = [it.get("title", "") for it in items]
                            self.logger.info(f"[ReasoningBank] distilled {len(items)} text items "
                                             f"(label={'success' if is_success else 'failure'}) "
                                             f"for task_id={task_id}: {titles}")
                    except Exception:
                        pass
                    bank.add_items(items, persist=True, update_index=True)
                    # Log persistence and index update details
                    try:
                        self.logger.info(f"[ReasoningBank] bank updated: path={bank.bank_path}, "
                                         f"index={bank.index_path}, total_items={len(bank.items)}")
                    except Exception:
                        pass
                else:
                    self.logger.info("[ReasoningBank] no items distilled for this episode")
        except Exception as e:
            self.logger.error(f"Reasoning bank distillation failed: {e}")
            import traceback
            traceback.print_exc()
        
        # End conversation for this task if training data collection is enabled
        if hasattr(self.agent, 'training_collector') and self.agent.training_collector:
            collector = self.agent.training_collector
            if collector and collector.enabled and collector.current_conversation_id:
                # Create conversation summary
                conversation_summary = {
                    "task_id": config_file.split('/')[-1].split('.')[0],
                    "site": site,
                    "sub_domain": '',
                    "success": score,
                    "final_url": current_url,
                    "task_completed": True,
                    "task_description": intent
                }
                
                # End the conversation
                if self.args.save_examples_memory:
                    saved_file = collector.end_conversation(conversation_summary, score)
                    if saved_file:
                        self.logger.info(f"Conversation saved: {saved_file}")
                        
                        # Self-evolving graph memory: add successful trajectories online
                        if score == 1 and getattr(self.args, 'use_self_evolving_memory', False):
                            if hasattr(self.agent, '_add_successful_trajectory_to_graph'):
                                success = self.agent._add_successful_trajectory_to_graph(
                                    trajectory_file=saved_file,
                                    task_description=intent,
                                    domain=site,
                                )
                                if success:
                                    self.logger.info(f"[SelfEvolve] Successfully added to graph memory")
                                else:
                                    self.logger.info(f"[SelfEvolve] Failed to add to graph memory")
                    else:
                        self.logger.info("Conversation not saved")
                else:
                    self.logger.info("not save_examples_memory")
    
    