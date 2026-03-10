"""LLM configuration for different model types"""
import argparse
from typing import Dict, List, Any
import base64
from openai import OpenAI
import os
from transformers import AutoProcessor
import torch
import sys
import logging
from PIL import Image
from io import BytesIO
from openai.types.chat import ChatCompletionMessage

class DirectVLLMModel:
    """Direct vLLM model wrapper that can be used without qwen_agent"""
    
    def __init__(self, model_name: str, server_url: str, api_key: str = "EMPTY", **kwargs):
        self.model_name = model_name
        self.server_url = server_url
        self.api_key = api_key
        self.logger = logging.getLogger("logger")
        self.client = OpenAI(
            base_url=server_url,
            api_key=api_key
        )
        self.temperature = kwargs.get('temperature', 0.2)
        self.top_p = kwargs.get('top_p', 0.9)
        self.max_tokens = kwargs.get('max_tokens', 2048)
        self.last_usage: Dict[str, int] | None = None
        self.usage_counters: Dict[str, int] = {
            "calls_total": 0,
            "calls_with_usage": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
            "reasoning_tokens": 0,
        }

    @staticmethod
    def _as_int(value: Any) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _to_dict(value: Any) -> Dict[str, Any]:
        if value is None:
            return {}
        if isinstance(value, dict):
            return value
        if hasattr(value, "model_dump"):
            try:
                dumped = value.model_dump()
                if isinstance(dumped, dict):
                    return dumped
            except Exception:
                return {}
        out: Dict[str, Any] = {}
        for key in (
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "prompt_tokens_details",
            "completion_tokens_details",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        ):
            if hasattr(value, key):
                out[key] = getattr(value, key)
        return out

    def _extract_usage(self, response: Any) -> Dict[str, int]:
        usage_obj = getattr(response, "usage", None)
        usage_dict = self._to_dict(usage_obj)
        if not usage_dict:
            return {}

        prompt_tokens = self._as_int(usage_dict.get("prompt_tokens", 0))
        completion_tokens = self._as_int(usage_dict.get("completion_tokens", 0))
        total_tokens = self._as_int(usage_dict.get("total_tokens", prompt_tokens + completion_tokens))

        prompt_details = self._to_dict(usage_dict.get("prompt_tokens_details"))
        completion_details = self._to_dict(usage_dict.get("completion_tokens_details"))

        cache_read_tokens = self._as_int(
            usage_dict.get("cache_read_input_tokens", prompt_details.get("cached_tokens", 0))
        )
        cache_write_tokens = self._as_int(
            usage_dict.get("cache_creation_input_tokens", prompt_details.get("cache_creation_tokens", 0))
        )
        reasoning_tokens = self._as_int(completion_details.get("reasoning_tokens", 0))

        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "cache_read_tokens": cache_read_tokens,
            "cache_write_tokens": cache_write_tokens,
            "reasoning_tokens": reasoning_tokens,
        }

    def _record_usage(self, usage: Dict[str, int]) -> None:
        self.usage_counters["calls_total"] += 1
        if not usage:
            self.logger.info(
                f"[TokenUsage][Call] model={self.model_name} server={self.server_url} usage_unavailable=True"
            )
            return

        self.usage_counters["calls_with_usage"] += 1
        for key in (
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "cache_read_tokens",
            "cache_write_tokens",
            "reasoning_tokens",
        ):
            self.usage_counters[key] += usage.get(key, 0)
        self.last_usage = usage
        self.logger.info(
            "[TokenUsage][Call] "
            f"model={self.model_name} server={self.server_url} "
            f"prompt_tokens={usage.get('prompt_tokens', 0)} "
            f"completion_tokens={usage.get('completion_tokens', 0)} "
            f"total_tokens={usage.get('total_tokens', 0)} "
            f"cache_read_tokens={usage.get('cache_read_tokens', 0)} "
            f"cache_write_tokens={usage.get('cache_write_tokens', 0)} "
            f"reasoning_tokens={usage.get('reasoning_tokens', 0)}"
        )

    def reset_usage_counters(self) -> None:
        self.last_usage = None
        for key in self.usage_counters:
            self.usage_counters[key] = 0

    def get_usage_counters(self) -> Dict[str, int]:
        return dict(self.usage_counters)
    
    def chat(self, messages: List[Dict], stream: bool = False, **kwargs):
        """Chat with the model using simplified message format"""
        # Prepare function calling parameters
        call_params = {
            "model": self.model_name,
            "messages": messages,
            "stream": stream,
            "temperature": kwargs.get('temperature', self.temperature),
            "top_p": kwargs.get('top_p', self.top_p),
            "max_tokens": kwargs.get('max_tokens', self.max_tokens),
            "n": kwargs.get('n', 1),
        }
        
        # Call the model
        response = self.client.chat.completions.create(**call_params)
        usage = self._extract_usage(response)
        self._record_usage(usage)
        
        if stream:
            return response, None, None
        else:
            return response.choices[0].message, None, None

class DirectTransformersModel:
    """Direct Transformers model wrapper for Qwen2.5-VL with experience handling"""
    
    def __init__(self, model_name: str, **kwargs):
        self.checkpoint_path = kwargs.get('checkpoint_path', model_name)
        self.model_name = self.checkpoint_path if self.checkpoint_path != model_name else model_name
        self.logger = logging.getLogger("logger")
        self.temperature = kwargs.get('temperature', 0.1)
        self.top_p = kwargs.get('top_p', 0.9)
        self.args = kwargs.get('args', None)
        if self.args is None:
            raise ValueError("DirectTransformersModel requires args")
        if not hasattr(self.args, "max_tokens"):
            raise ValueError("args.max_tokens is required for DirectTransformersModel")
        self.max_tokens = int(self.args.max_tokens)
        if self.max_tokens <= 0:
            raise ValueError(f"args.max_tokens must be > 0, got {self.max_tokens}")
        self.last_usage: Dict[str, int] | None = None
        self.usage_counters: Dict[str, int] = {
            "calls_total": 0,
            "calls_with_usage": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
            "reasoning_tokens": 0,
        }
        # Load processor and tokenizer - use base model for Qwen3-VL checkpoints
        if '3' in self.checkpoint_path and '2_5' not in self.checkpoint_path:
            processor_path = "Qwen/Qwen3-VL-8B-Instruct"
            print(f"Using Qwen3-VL base processor from: {processor_path}")
        else:
            processor_path = self.checkpoint_path
        self.processor = AutoProcessor.from_pretrained(processor_path, use_fast=True)
        self.tokenizer = self.processor.tokenizer
        
        # Import the custom model class
        train_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "CoMEM-Agent-train"))
        if not os.path.isdir(train_repo_root):
            raise FileNotFoundError(
                f"Could not find CoMEM-Agent-train at {train_repo_root}. "
                "Expected this repo layout: <root>/CoMEM-Agent-Inference and <root>/CoMEM-Agent-train."
            )
        if train_repo_root not in sys.path:
            sys.path.insert(0, train_repo_root)
        if '2_5' in self.args.checkpoint_path:
            if 'full-sft' in self.args.model:
                print('Using 2_5 full-sft model')
                from src_agent.training.qwenVL_inference_full_sft import Qwen2_5_VLForConditionalGeneration_new
            else:
                print('Using 2_5 normal model')
                from src_agent.training.qwenVL_inference import Qwen2_5_VLForConditionalGeneration_new
            self.model = Qwen2_5_VLForConditionalGeneration_new.from_pretrained(
                self.checkpoint_path,
                torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
                device_map="auto",
                low_cpu_mem_usage=True
            )
        elif '3' in self.args.checkpoint_path:
            print('Using 3 VL model')
            print(f"Loading model from checkpoint: {self.checkpoint_path}")
            from src_agent.training.qwen3VL_compressor import Qwen3VLForConditionalGeneration_new
            self.model = Qwen3VLForConditionalGeneration_new.from_pretrained(
                self.checkpoint_path,
                torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
                device_map="auto",
                low_cpu_mem_usage=True
            )
        else:
            if 'full-sft' in self.args.model:
                print('Using full-sft model')
                from src_agent.training.qwenVL_inference_full_sft import Qwen2_5_VLForConditionalGeneration_new
            else:
                print('Using normal model')
                from src_agent.training.qwenVL_inference import Qwen2_5_VLForConditionalGeneration_new
            self.model = Qwen2_5_VLForConditionalGeneration_new.from_pretrained(
                self.checkpoint_path,
                torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
                device_map="auto",
                low_cpu_mem_usage=True
            )
        
        # Load model_inf weights from checkpoint with key remapping
        # Checkpoint has old structure: model_inf.model.layers.* and model_inf.visual.*
        # Current model expects: model_inf.model.language_model.layers.* and model_inf.model.visual.*
        self._load_model_inf_from_checkpoint()
        self._verify_model_inf_weights()
    
    def _remap_checkpoint_key(self, key: str) -> str:
        """Remap a checkpoint key from old naming to current model structure."""
        if key.startswith('model_inf.model.layers.'):
            return key.replace('model_inf.model.layers.', 'model_inf.model.language_model.layers.')
        if key.startswith('model_inf.model.embed_tokens'):
            return key.replace('model_inf.model.embed_tokens', 'model_inf.model.language_model.embed_tokens')
        if key.startswith('model_inf.model.norm'):
            return key.replace('model_inf.model.norm', 'model_inf.model.language_model.norm')
        if key.startswith('model_inf.visual.'):
            return key.replace('model_inf.visual.', 'model_inf.model.visual.')
        return key

    def _resolve_module_and_param(self, dotted_key: str):
        """Walk the module tree and return (parent_module, param_name) or None."""
        parts = dotted_key.split('.')
        module = self.model
        for part in parts[:-1]:
            if not hasattr(module, part):
                return None
            module = getattr(module, part)
        param_name = parts[-1]
        if not hasattr(module, param_name):
            return None
        return module, param_name

    def _load_model_inf_from_checkpoint(self):
        """Load model_inf and knowledge_processor weights from checkpoint.

        The checkpoint uses old key names (e.g. model_inf.model.layers.*) that
        no longer match the current transformers model structure (which nests
        them under model_inf.model.language_model.layers.*).

        We remap the keys and use accelerate's ``set_module_tensor_to_device``
        so that meta-device parameters (left behind by ``device_map="auto"``)
        are properly materialised on the correct device.
        """
        import os
        from safetensors import safe_open
        from accelerate.utils import set_module_tensor_to_device

        safetensor_files = [f for f in os.listdir(self.checkpoint_path) if f.endswith('.safetensors')]
        if not safetensor_files:
            print("No safetensor files found in checkpoint, skipping weight loading")
            return

        target_device = next(
            (p.device for p in self.model.parameters() if p.device.type != 'meta'),
            torch.device('cuda'),
        )

        loaded_count = 0
        kp_loaded_count = 0
        mi_loaded_count = 0
        missing_keys = []

        for sf_file in sorted(safetensor_files):
            sf_path = os.path.join(self.checkpoint_path, sf_file)
            with safe_open(sf_path, framework='pt', device='cpu') as f:
                for key in f.keys():
                    if not (key.startswith('model_inf.') or key.startswith('knowledge_processor.')):
                        continue

                    new_key = self._remap_checkpoint_key(key)
                    resolved = self._resolve_module_and_param(new_key)
                    if resolved is None:
                        missing_keys.append(new_key)
                        continue

                    module, param_name = resolved
                    old_param = getattr(module, param_name)
                    tensor = f.get_tensor(key)

                    if old_param.shape != tensor.shape:
                        print(f"Shape mismatch for {new_key}: checkpoint {tensor.shape} vs model {old_param.shape}")
                        missing_keys.append(new_key)
                        continue

                    param_device = target_device if old_param.device.type == 'meta' else old_param.device
                    set_module_tensor_to_device(
                        module, param_name,
                        device=param_device,
                        value=tensor.to(torch.bfloat16),
                    )
                    loaded_count += 1
                    if key.startswith('knowledge_processor.'):
                        kp_loaded_count += 1
                    elif key.startswith('model_inf.'):
                        mi_loaded_count += 1

        print(f"[model_inf_loader] Loaded {loaded_count} weights "
              f"(model_inf: {mi_loaded_count}, Q-Former: {kp_loaded_count})")
        if missing_keys:
            print(f"[model_inf_loader] Warning: {len(missing_keys)} keys not found (first 5): {missing_keys[:5]}")
        print(f"[model_inf_loader] config.hidden_size={self.model.config.hidden_size} "
              f"(5120=32B, 3584=7B); checkpoint_path={self.checkpoint_path}")

        # accelerate's device_map="auto" attaches AlignDevicesHook to every
        # sub-module.  Because from_pretrained could not load model_inf weights
        # (old key naming), those hooks still believe the parameters live on
        # meta-device and silently substitute uninitialised data during forward.
        # Now that we have loaded the real weights via set_module_tensor_to_device,
        # strip the hooks so model_inf runs with the actual parameter tensors.
        from accelerate.hooks import remove_hook_from_module
        removed = 0
        for module in self.model.model_inf.modules():
            if hasattr(module, '_hf_hook'):
                remove_hook_from_module(module)
                removed += 1
        print(f"[model_inf_loader] Removed {removed} accelerate hooks from model_inf")

    def _verify_model_inf_weights(self):
        """Verify model_inf and knowledge_processor parameters have no NaN/Inf (fail fast)."""
        bad_params = []
        for name, param in self.model.model_inf.named_parameters():
            if param.isnan().any().item() or param.isinf().any().item():
                bad_params.append(f"model_inf.{name}")
        for name, param in self.model.knowledge_processor.named_parameters():
            if param.isnan().any().item() or param.isinf().any().item():
                bad_params.append(f"knowledge_processor.{name}")
        if bad_params:
            raise RuntimeError(
                f"Checkpoint has NaN/Inf in parameters (first 5): {bad_params[:5]}. "
                f"Checkpoint may be corrupted or architecture mismatch. Path: {self.checkpoint_path}"
            )

    def _record_usage(self, prompt_tokens: int, completion_tokens: int, reasoning_tokens: int = 0) -> None:
        usage = {
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "total_tokens": int(prompt_tokens + completion_tokens),
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
            "reasoning_tokens": int(reasoning_tokens),
        }
        self.last_usage = usage
        self.usage_counters["calls_total"] += 1
        self.usage_counters["calls_with_usage"] += 1
        for key in (
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "cache_read_tokens",
            "cache_write_tokens",
            "reasoning_tokens",
        ):
            self.usage_counters[key] += usage[key]
        self.logger.info(
            "[TokenUsage][Call] "
            f"model={self.model_name} server=local_transformers "
            f"prompt_tokens={usage['prompt_tokens']} "
            f"completion_tokens={usage['completion_tokens']} "
            f"total_tokens={usage['total_tokens']} "
            f"cache_read_tokens={usage['cache_read_tokens']} "
            f"cache_write_tokens={usage['cache_write_tokens']} "
            f"reasoning_tokens={usage['reasoning_tokens']}"
        )

    def reset_usage_counters(self) -> None:
        self.last_usage = None
        for key in self.usage_counters:
            self.usage_counters[key] = 0

    def get_usage_counters(self) -> Dict[str, int]:
        return dict(self.usage_counters)
        
    def process_vision_info(self, conversation):
        """Process vision information from conversation"""
        image_inputs = []
        
        for message in conversation:
            if isinstance(message['content'], list):
                for item in message['content']:
                    if item['type'] == 'image_url':
                        image_url = item['image_url']['url']
                        image_bytes = base64.b64decode(image_url.split(',')[1])
                        image = Image.open(BytesIO(image_bytes))
                        image_inputs.append(image)
        
        return image_inputs
    
    def knowledge_processor_vlm(self, processor, inputs, texts=None, images=None, tokenizer=None, formatted_prompt=None):
        """Process experience information for VLM"""
        # Default tokens for image processing
        DEFAULT_IM_START_TOKEN = "<|im_start|>"
        DEFAULT_IM_END_TOKEN = "<|im_end|>"
        DEFAULT_IMAGE_TOKEN = "<|image_pad|>"
        VISION_START_TOKEN = "<|vision_start|>"
        VISION_END_TOKEN = "<|vision_end|>"
        
        all_experience_input_ids = [] 
        all_experience_pixel_values = []
        all_experience_image_grid_thw = []
        for trajectory_actions, trajectory_images in zip(texts, images):
            trajectory_text = ""
            trajectory_image = []
            for action, image_base64 in zip(trajectory_actions, trajectory_images):
                if isinstance(image_base64, dict) and image_base64.get('url', '').startswith('data:image/png;base64,'):
                    image_bytes = base64.b64decode(image_base64.get('url', '').split(',')[1])
                elif isinstance(image_base64, str) and image_base64.startswith('data:image/png;base64,'):
                    image_bytes = base64.b64decode(image_base64.split(',')[1])
                else:
                    image_bytes = base64.b64decode(image_base64)
                image = Image.open(BytesIO(image_bytes))
                trajectory_image.append(image)
                trajectory_text += f"{DEFAULT_IM_START_TOKEN}user\n{VISION_START_TOKEN}{DEFAULT_IMAGE_TOKEN}{VISION_END_TOKEN}{action}{DEFAULT_IM_END_TOKEN}\n"
            if trajectory_image:
                e_inputs = processor(text=[trajectory_text], images=trajectory_image, padding=False, return_tensors='pt')
                e_input_ids = e_inputs['input_ids'].squeeze(0)
                e_pixel_values = e_inputs['pixel_values']
                e_image_grid_thw = e_inputs['image_grid_thw']
                all_experience_pixel_values.append(e_pixel_values)
                all_experience_image_grid_thw.append(e_image_grid_thw)
            else:
                e_input_ids = processor.tokenizer(trajectory_text, add_special_tokens=False, padding=False, return_tensors='pt')['input_ids'].squeeze(0)
            
            all_experience_input_ids.append(e_input_ids)

        
        inputs['experience_input_ids'] = all_experience_input_ids
        inputs['experience_pixel_values'] = all_experience_pixel_values
        inputs['experience_image_grid_thw'] = all_experience_image_grid_thw
        
        return inputs
    
    def generate_response_with_experience(self, image=None, prompt=None, experience_texts=None, experience_images=None, file_id_list=None, conversation=None, experience_embedding=None):
        """Generate response with experience texts and images"""
        
        if not conversation:
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image", "image": image}
                    ],
                }
            ]
        
        formatted_prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True)
        # print('formatted_prompt:', formatted_prompt)
        image_inputs = self.process_vision_info(conversation)
        # print('image_number:', len(image_inputs))
        
        inputs = self.processor(
            text=[formatted_prompt],
            images=image_inputs,
            return_tensors="pt",
        ).to("cuda")
        file_id_list = None
        if file_id_list is not None:
            inputs['file_id_list'] = file_id_list
            inputs_with_experience = inputs
        else:
            # Process experience information
            inputs_with_experience = self.knowledge_processor_vlm(
                processor=self.processor,
                inputs=inputs,
                texts=experience_texts,
                images=experience_images,
                tokenizer=self.tokenizer,
                formatted_prompt=formatted_prompt
            ).to("cuda")
        
        generated_ids = self.model.generate(
            **inputs_with_experience, 
            max_new_tokens=self.max_tokens,
            use_cache=True, 
            temperature=self.temperature,
            top_p=self.top_p,
        )
        
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs_with_experience.input_ids, generated_ids)
        ]

        # Token accounting for local continuous-memory model.
        input_ids = inputs_with_experience.get("input_ids")
        if input_ids is None:
            raise ValueError("inputs_with_experience missing input_ids for token accounting")
        if not torch.is_tensor(input_ids):
            raise TypeError(f"inputs_with_experience['input_ids'] must be a tensor, got {type(input_ids)}")
        prompt_tokens = int(input_ids.numel())

        experience_prompt_tokens = 0
        experience_input_ids = inputs_with_experience.get("experience_input_ids")
        if experience_input_ids is not None:
            if isinstance(experience_input_ids, list):
                for item in experience_input_ids:
                    if not torch.is_tensor(item):
                        raise TypeError(f"experience_input_ids entries must be tensors, got {type(item)}")
                    experience_prompt_tokens += int(item.numel())
            elif torch.is_tensor(experience_input_ids):
                experience_prompt_tokens = int(experience_input_ids.numel())
            else:
                raise TypeError(
                    f"experience_input_ids must be list[tensor] or tensor, got {type(experience_input_ids)}"
                )

        completion_tokens = 0
        for out_ids in generated_ids_trimmed:
            if not torch.is_tensor(out_ids):
                raise TypeError(f"generated_ids_trimmed entries must be tensors, got {type(out_ids)}")
            completion_tokens += int(out_ids.numel())
        self._record_usage(prompt_tokens + experience_prompt_tokens, completion_tokens, reasoning_tokens=0)
        
        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        output_text = output_text[0]
        return output_text
    
    def chat(self, messages: List[Dict], stream: bool = False, 
             experience_texts=None, experience_images=None, file_id_list=None):
        """Chat with the model using transformers with experience support"""
        if stream:
            raise NotImplementedError("Streaming not yet implemented for transformers models")
        # Check if experience data is provided
        has_experience = False
        if experience_texts is not None:
            # Check if any experience text is not empty
            has_experience = any(len(text_list) > 0 for text_list in experience_texts)
        if experience_images is not None:
            # Check if any experience image list is not empty
            has_experience = any(len(img_list) > 0 for img_list in experience_images)

        if not has_experience:
            raise ValueError(
                "Continuous-memory model invoked without experience data. "
                "Ensure memory retrieval is enabled and returns at least one trajectory."
            )
        
        else:
            print("Generating response with experience...")
            # Generate response with experience
            response_text = self.generate_response_with_experience(
                experience_texts=experience_texts,
                experience_images=experience_images,
                file_id_list=file_id_list,
                conversation=messages
            )
            
            # Create OpenAI-style response
            return ChatCompletionMessage(
                role="assistant",
                content=response_text,
                function_call=None,
                tool_calls=None
            ), None, None


def create_direct_vllm_model(args: argparse.Namespace, model_name: str = None) -> DirectVLLMModel:
    """Create a direct vLLM model instance"""
    if model_name is None:
        model_name = args.model
    
    model_name_map = {
        'qwen2.5-vl': 'Qwen/Qwen2.5-VL-7B-Instruct',
        # 'qwen2.5-vl': 'qwen/qwen-2.5-vl-7b-instruct',
        'qwen2-vl': 'Qwen/Qwen2-VL-7B-Instruct',
        'qwen3-vl':  'Qwen/Qwen3-VL-8B-Instruct',
        # OpenRouter variant (served name differs from HF repo id)
        'qwen3-vl-or': 'qwen/qwen3-vl-8b-instruct',
        'ui-tars': 'ByteDance-Seed/UI-TARS-1.5-7B',
        # 'ui-tars': 'bytedance/ui-tars-1.5-7b',
        'ui-ins-7b': 'Tongyi-MiA/UI-Ins-7B',
        'ui-ins-32b': 'Tongyi-MiA/UI-Ins-32B',
        'websight': 'WenyiWU0111/websight-7B_combined',
        'cogagent': 'zai-org/cogagent-9b-20241220',
        'qwen2.5-vl-32b': 'Qwen/Qwen2.5-VL-32B-Instruct',
        # 'qwen2.5-vl-32b': 'qwen/qwen2.5-vl-32b-instruct',
        'fuyu': 'adept/fuyu-8b',
        'gemini': 'google/gemini-2.5-pro',
        'claude': 'anthropic/claude-sonnet-4',
        'gpt-4o': 'openai/gpt-4o',
    }
    model_server_map = {
        'qwen2.5-vl': 'http://localhost:8000/v1',
        'qwen2-vl': 'http://localhost:8002/v1',
        'websight': 'http://localhost:8002/v1',
        'ui-ins-7b': 'http://localhost:8006/v1',
        'ui-ins-32b': 'http://localhost:8005/v1',
        'ui-tars': 'http://localhost:8001/v1',
        'cogagent': 'http://localhost:8002/v1',
        'fuyu': 'http://localhost:8002/v1',
        'qwen2.5-vl-32b': 'http://localhost:8004/v1',
        # If you host Qwen3-VL locally with vLLM, use a dedicated port (e.g., 8007)
        'qwen3-vl': 'http://localhost:8007/v1',
        # OpenRouter endpoint for Qwen3-VL
        'qwen3-vl-or': 'https://openrouter.ai/api/v1',
        'gemini': 'https://openrouter.ai/api/v1',
        'claude': 'https://openrouter.ai/api/v1',
        'gpt-4o': 'https://openrouter.ai/api/v1',
    }

    model_name_ = model_name_map.get(model_name, model_name)
    server_url = model_server_map.get(model_name, 'http://localhost:8000/v1')
    # Prefer explicit arg, then environment variable, finally EMPTY
    api_key = getattr(args, 'open_router_api_key', None) or os.getenv('OPENROUTER_API_KEY', 'EMPTY')
    # Allow runtime overrides for quick experiments
    # - args.model_server_url (e.g., http://localhost:8007/v1)
    # - args.model_name_override (e.g., Qwen/Qwen3-VL-8B-Instruct)
    # - args.api_key_override (e.g., a different OpenRouter key)
    server_url = getattr(args, 'model_server_url', server_url)
    model_name_override = getattr(args, 'model_name_override', None)
    if model_name_override:
        model_name_ = model_name_override
    api_key = getattr(args, 'api_key_override', api_key)
    # server_url = 'https://openrouter.ai/api/v1'
    # api_key = ''
    print('model_name', model_name_)
    print('server_url', server_url)
    # Do not print full API keys; mask if present
    if api_key and api_key != 'EMPTY':
        print('api_key', f"{api_key[:6]}...{api_key[-4:]}")
    else:
        print('api_key', api_key)
    
    return DirectVLLMModel(
        model_name=model_name_,
        server_url=server_url,
        api_key=api_key,
        temperature=0.2,
        top_p=0.9,
        max_tokens=256,
    )


def create_direct_transformers_model(args: argparse.Namespace, model_name: str = None) -> DirectTransformersModel:
    """Create a direct Transformers model instance"""
    model_name_map = {
        'agent-qformer-full-sft': 'WenyiWU0111/agent-qformer-sft-qwen-large-memory-5000-merged',
        'agent-qformer-full-sft-rl': '/home/wenyi/rl_results/train/memory_agent_rl_v1/_actor/agent_rl_state1_60step_safetensors',
        'agent-qformer': 'WenyiWU0111/lora_qformer_test_V4-700_merged',
        'ui-tars': 'WenyiWU0111/lora_qformer_uitars_test_V1-400_merged'
    }
    if model_name is None:
        model_name = model_name_map.get(args.model, args.model)
    else:
        model_name = model_name_map.get(model_name, model_name)
    
    checkpoint_path = getattr(args, "checkpoint_path", None)
    if checkpoint_path is None:
        checkpoint_path = model_name
    
    return DirectTransformersModel(
        model_name=model_name,
        checkpoint_path=checkpoint_path,
        temperature=0.1,
        top_p=0.001,
        args=args,
    )


def create_direct_model(args: argparse.Namespace):
    """Create a direct model instance based on model type"""
    if args.use_continuous_memory:
        return create_direct_transformers_model(args)
    else:
        # Default to vLLM
        return create_direct_vllm_model(args)


def load_grounding_model_vllm(args: argparse.Namespace):
    """
    Load grounding model using vLLM server with OpenAI client.
    
    Args:
        args: Arguments object
        
    Returns:
        Grounding model client
    """
    # Use grounding_model_name from args, default to ui-ins-7b
    grounding_model_name = getattr(args, 'grounding_model_name', 'ui-ins-7b')
    grounding_model = create_direct_vllm_model(args, model_name=grounding_model_name)
    return grounding_model

def load_tool_llm(args: argparse.Namespace, model_name=None) -> DirectVLLMModel:
    """Load tool LLM"""
    # Use tool_model_name from args if available, otherwise use provided model_name or default
    if model_name is None:
        model_name = getattr(args, 'tool_model_name', 'qwen2.5-vl')
    tool_model = create_direct_vllm_model(args, model_name=model_name)
    return tool_model

