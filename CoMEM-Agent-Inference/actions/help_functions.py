import json
import re
from typing import Optional, Dict
from agent.llm_config import DirectVLLMModel

def parse_action_json(message: str) -> Optional[Dict]:
    """
    Parses the action JSON from a ChatCompletionMessage content string.

    Args:
        message (str): The content string from a ChatCompletionMessage.

    Returns:
        dict or None: Parsed JSON dictionary if found, else None.
    """
    # Pattern to extract content between '<action>' and '</action>'
    pattern = r'<action>\s*(\{.*\})\s*</action>'
    match = re.search(pattern, message)
    if match:
        try:
            message = match.group(1)
            action_json = json.loads(message)
            return {'function_call': action_json}
        except Exception as e:
            # print(f"Failed to parse JSON: {e}")
            pass
    # Pattern to extract content after 'Action: '
    pattern = r'Action:\s*(\{.*\})'
    match = re.search(pattern, message)
    if match:
        try:
            message = match.group(1)
            action_json = json.loads(match.group(1))
            return {'function_call': action_json}
        except Exception as e:
            # print(f"Failed to parse JSON: {e}")
            pass
    # ```json
    # {"name": "click", "arguments": {"description": "27", "reasoning": "I need to select 'Sydney, New South Wales, Australia' as the destination to book a flight."}}
    # ```
    pattern = r"```json\s*([\s\S]*?)\s*```"
    matches = re.findall(pattern, message)
    if matches:
        json_str = matches[0]
        try:
            action_json = json.loads(json_str)
            result = {'function_call': action_json}
            return result
        except Exception as e:
            # print(f"Failed to parse JSON: {e}")
            pass
    # pattern = r'```json\s*(\{.*\})\s*```'
    # match = re.search(pattern, message, re.DOTALL)
    if "```json" in message:
        message = message.split("```json")[1].split("```")[0].strip()#.strip('\n').strip('\\n')
        try:
            action_json = json.loads(message)
            result = {'function_call': action_json}
            return result
        except Exception as e:
            # print(f"Failed to parse JSON: {e}")
            return message
    try:
        action_json = json.loads(message)
        if isinstance(action_json, dict) and "name" in action_json and "arguments" in action_json:
            return {'function_call': action_json}
    except Exception as e:
        # print(f"Failed to parse JSON: {e}")
        return message
    return message


def parse_natural_language_with_llm(content: str, tool_llm: DirectVLLMModel) -> str:
        """Use LLM to parse natural language content and extract action information"""
        # Create a prompt for the LLM to parse the content
        system_prompt = """You are an expert at parsing natural language responses and converting them into structured actions for a GUI automation agent.

Available actions:
- click: Click on elements by describing what you want to click
- selection: Select an option from a dropdown menu by describing what you want to select
- type: Type text into input fields by describing the field
- press_key: Press specific keys (enter, delete, space, etc.)
- scroll: Scroll the page in different directions (up, down, left, right)
- wait: Wait for a specified number of seconds
- stop: Stop the task and provide final answer
- map_search: Navigate to Google Maps for geographical searches
- content_analyzer: Analyze page content and images (results will be available for next step)

Parse the given content and return a key-value list with the following structure:

action_type: click|selection|type|press_key|scroll|wait|stop|map_search|content_analyzer
element_id: id of the element to interact with (for click, selection and type action)
coords: coordinates of the element to interact with (for click, selection and type action), in the format of "<point>x1 y1</point>", and it should be valid with two numbers, without any other text!
description: description of what to click or select (for click and selection action)
text: text to type (for type action)
field_description: description of the field (for type action)
key: key to press (for press_key action)
direction: scroll direction (for scroll action)
seconds: number of seconds (for wait action)
answer: final answer (for stop action)
query: query to search (for map_search action)
reasoning: why this action is needed

EXAMPLES:

For a click action:

action_type: click
element_id: x
coords: <point>x1 y1</point>
description: the search button
reasoning: Need to click the search button to submit the query

For a selection action:

action_type: selection
element_id: x
coords: <point>x1 y1</point>
description: the price option of the dropdown menu want to select from
reasoning: Need to select the price option of the dropdown menu to select the option

For a type action:

action_type: type
element_id: x
coords: <point>x1 y1</point>
text: Sydney Opera House
field_description: the search input field
reasoning: Need to type the search query into the search field

For a press_key action:

action_type: press_key
key: enter
reasoning: Need to press the enter key to submit the query

For a scroll action:

action_type: scroll
direction: down
reasoning: Need to scroll down to load more content


For a wait action:

action_type: wait
seconds: 2.0
reasoning: Need to wait for 2 seconds to load the page


For a stop action (task completion):

action_type: stop
answer: Yes, there is a Ferris wheel in the center of Shanghai. It is the Sky Ring Ferris Wheel in Joy City Shanghai.
reasoning: The information confirms the presence of the Sky Ring Ferris Wheel in the center of Shanghai

For a map_search action:

action_type: map_search
query: Sydney Opera House
reasoning: Need to search for the Sydney Opera House on Google Maps

For a content_analyzer action:

action_type: content_analyzer
reasoning: Need to analyze the page content and images


IMPORTANT: 
1. If the content indicates that a task is complete or provides a final answer, use action_type "stop" with the answer.
2. Ensure all key-value pairs are on separate lines.
3. Values should not contain extra quotes.

REMEMBER: Output ONLY valid key-value pairs, nothing else."""

        user_prompt = f"Parse this content and extract the action:\n\n{content.split('assistant')[0]}"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        # Call the LLM
        result = ''
        while result == '':
            response, _, _ = tool_llm.chat(messages=messages, stream=False)
            result = response.content
            print(f"LLM response: {result}")
            if result != '':
                break
        return result