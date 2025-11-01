import re
from .actions import ActionTypes
import PIL.Image as Image
from io import BytesIO

def get_coords_from_grounding_model(action, element, grounding_model, tokenizer, image):
    # if element == '' or element is None:
    #     coords = re.sub(r'[^\d\s,.-]', '', action).strip()
    #     coords = re.split(r'[,\s]+', coords)
    #     try:
    #         return [float(coords[0]), float(coords[1])]
    #     except:
    #         return [0, 0]
    
    instruct = "You are a grounding model, given the screenshot and the target element description, you need to identify the coordinates of the given element and return them in the format of click(point='<point>x1 y1</point>')."
    query = "Target element description: " + element + "\nWhat's the coordinates of the target element in the screenshot? You should return as click(point='<point>x1 y1</point>')"
    
    # Check if grounding_model is an OpenAI client (has chat.completions)
    # if hasattr(grounding_model, 'chat'):
    # Use OpenAI client format
    try:
        messages=[
            {"role": "system", "content": instruct},
            {"role": "user", "content": [
                {"type": "text", "text": query},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}}
            ]}
        ]
        response, _, _ = grounding_model.chat(messages=messages, stream=False)
        response_text = response.content
        print(f"Grounding model response: {response_text}")
        
    except Exception as e:
        print(f"Error calling grounding model: {e}")
        return [0, 0]
    # elif tokenizer is not None:
    #     # Use local model (original code)
    #     message = [{"role": "system", "content": [{"type": "text", "text": instruct}]},
    #            {"role": "user", "content": [{"type": "text", "text": query}, {"type": "image", "image": image}]}]
    #     inputs = tokenizer.apply_chat_template(
    #                             message,
    #                             add_generation_prompt=True,
    #                             tokenize=True,
    #                             return_tensors="pt",
    #                             return_dict=True,
    #                         ).to(grounding_model.device)
    #     with torch.no_grad():
    #         outputs = grounding_model.generate(**inputs)
    #         outputs = outputs[:, inputs["input_ids"].shape[1]:]
    #         response_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    #         print(f"Grounding model response: {response_text}")
    # else:
    #     # No tokenizer available, return default coordinates
    #     print("No tokenizer available for grounding model")
    #     return [0, 0]
    coords = re.sub(r'[^\d\s,.-]', '', response_text).strip()
    coords = re.split(r'[,\s]+', coords)
    coordinates = []
    if 'x1' in response_text:
        coords[0] = coords[0][1:]
    if 'y1' in response_text:
        coords[1] = coords[1][1:]
        print(f"Extracted coordinates with x1: {coords}")
    for coord in coords:
        if coord:
            try:
                coordinates.append(float(coord))
            except:
                print(f"Invalid coordinate value: {coord}")
                coordinates.append(0)
    coordinates = coordinates[:2]
    print(f"Extracted coordinates: {coordinates}")
    return coordinates



def execute_pixel_action(responses, page, image_processor=None, observation=None, args=None):
    """
    Execute actions using Playwright based on the model's output
    
    Args:
        page: Playwright page object
        responses: Dictionary or list of dictionaries containing action data
        image_processor: Optional ImageObservationProcessor for visualization
        observation: Optional observation dict to update with visualization
    
    Returns:
        True if actions were executed, "DONE" if finished action was encountered
    """
    #########
    MAX_RETRIES = 3
    id2center = {}
    
    for attempt in range(MAX_RETRIES):
        try:
            # Take screenshot
            screenshot_bytes = page.screenshot()
            som_bboxes = image_processor.get_page_bboxes(page)
            screenshot_img = Image.open(BytesIO(screenshot_bytes))
            # Process the screenshot
            bbox_img, id2center, content_str = image_processor.draw_bounding_boxes(
                som_bboxes,
                screenshot_img,
                viewport_size=image_processor.viewport_size,
            )
            # If we reach here without an exception, we succeeded
            break
        except Exception as e:
            print(f"Error on attempt {attempt+1}/{MAX_RETRIES}: {e}")
    #########################################################
    if isinstance(responses, dict):
        responses = [responses]

    for response_id, response in enumerate(responses):
        # Extract action data from new action structure
        action_type = response.get("action_type")
        
        print(f"Executing {action_type} action...")

        # Set interaction point for visualization if image_processor is available
        if image_processor is not None:
            image_processor.set_interaction_point_from_action(response)

        if action_type == ActionTypes.CLICK:
            # Handle click action with description
            description = response.get("description", "").lower()
            reasoning = response.get("reasoning", "")
            # element_id = response.get("element_id", "")
            coords_str = response.get("coords", "")
            sorting_params = {
                '7770': ('&product_list_order=price&product_list_dir=asc', 'sort' in description),
                '9980': ('&sOrder=i_price&iOrderType=asc', reasoning and 'sort' in reasoning and 'price' in reasoning),
                '9980': ('&sOrder=dt_pub_date&iOrderType=desc', reasoning and 'sort' in reasoning and ('date' in reasoning or 'newest' in reasoning or 'recent' in reasoning))
            }
            
            for site_id, (param_string, condition) in sorting_params.items():
                if site_id in page.url and condition:
                    target_url = page.url + param_string
                    
                    # Try twice with error handling
                    for _ in range(2):
                        try:
                            page.goto(target_url)
                            return page
                        except Exception:
                            continue
                
            # try:
            #     element_id = response.get("element_id", "")
            #     element_center = image_processor.get_element_center(element_id) 
            #     viewport_size = page.viewport_size
            #     # page.mouse.click(element_center[0] * viewport_size["width"], element_center[1] * viewport_size["height"])
            #     page.mouse.click(element_center[0], element_center[1])
            #     print(f"Clicked at coordinates {element_center} for element: {description}")
            #     return page
            # except Exception as e:
            #     print(f"Error getting element center: {e}")
            # Must use grounding model to get coordinates
            get_coords = False
            try_maximum = 3
            while not get_coords and try_maximum > 0:
                if not args or not hasattr(args, 'grounding_model') or not args.grounding_model:
                    print(f"Error: grounding_model is required for click action but not available")
                    continue
                coords = get_coords_from_grounding_model(
                    coords_str, description, args.grounding_model, None, observation.get("image", None)
                )
                print(f"Coords: {coords}")
                if coords and len(coords) >= 2:
                    coords = coords[:2]
                    closest_item_id, distance = match_coordinates_to_item(coords, id2center, max_distance=50)
                    if closest_item_id is not None:
                        element_id = closest_item_id
                        get_coords = True
                    else:
                        try_maximum -= 1
                else:
                    print(f"Could not determine coordinates for: {description} Try again...")
                    try_maximum -= 1
            if not get_coords:
                final_coords = coords
                if len(final_coords) < 2:
                    final_coords = [0, 0]
            else:
                element_center = image_processor.get_element_center(element_id) 
                viewport_size = page.viewport_size
                final_coords = (element_center[0] * viewport_size["width"], element_center[1] * viewport_size["height"])
            page.mouse.click(final_coords[0], final_coords[1])
            print(f"Clicked at coordinates {final_coords} for element: {description}")

        elif action_type == ActionTypes.SELECT:
            # Handle select action
            element_id = response.get("element_id", "")
            description = response.get("description", "")
            reasoning = response.get("reasoning", "")
            coords_str = response.get("coords", "")
            field_description = f"the selection bar of the dropdown menu, and select {description} from it"
            get_coords = False
            try_maximum = 3
            while not get_coords and try_maximum > 0:
                if not args or not hasattr(args, 'grounding_model') or not args.grounding_model:
                    print(f"Error: grounding_model is required for select action but not available")
                    continue
                coords = get_coords_from_grounding_model(
                    coords_str, field_description, args.grounding_model, None, observation.get("image", None)
                )
                if coords and len(coords) >= 2:
                    coords = coords[:2]
                    closest_item_id, distance = match_coordinates_to_item(coords, id2center, max_distance=50)
                    if closest_item_id is not None:
                        element_id = closest_item_id
                        get_coords = True
                    else:
                        print(f"Could not determine coordinates for: {description} Try again...")
                        try_maximum -= 1
                else:
                    print(f"Could not determine coordinates for: {description} Try again...")
                    try_maximum -= 1
            if not get_coords:
                final_coords = coords
                if len(final_coords) != 2:
                    final_coords = [0, 0]
            else:
                element_center = image_processor.get_element_center(element_id) 
                viewport_size = page.viewport_size
                final_coords = (element_center[0] * viewport_size["width"], element_center[1] * viewport_size["height"])
            page.mouse.click(final_coords[0], final_coords[1])
            print(f"Clicked at coordinates {final_coords} for element: {description}")
        elif action_type == ActionTypes.TYPE:
            # Handle type action with field description
            # element_id = response.get("element_id", "")
            text = response.get("text", "")
            field_description = response.get("field_description", "")
            reasoning = response.get("reasoning", "")
            coords_str = response.get("coords", "")
            get_coords = False
            
            search_urls = {
                'wiki': 'https://en.wikipedia.org/w/index.php?search={}&title=Special%3ASearch&ns0=1',
                'bing': 'https://www.bing.com/search?q={}',
                '7770': 'http://ec2-3-146-212-252.us-east-2.compute.amazonaws.com:7770/catalogsearch/result/?q={}'
                # 'shopping': 'http://18.220.200.63:7770//catalogsearch/result/?q={}'
            }
            
            # Find which site we're on
            for site_key, url_template in search_urls.items():
                if site_key in page.url:
                    # Format the search URL with the query text
                    target_url = url_template.format(text.replace(' ', '+'))
                    try:
                        page.goto(target_url)
                        return page
                    except Exception:
                        pass
            else:
                # try:
                #     element_id = response.get("element_id", "")
                #     coords = image_processor.get_element_center(element_id) 
                #     viewport_size = page.viewport_size
                #     page.mouse.click(coords[0] * viewport_size["width"], coords[1] * viewport_size["height"])
                #     print(f"Clicked at coordinates {coords} for element: {field_description}")
                #     click_success = True
                # except Exception as e:
                #     print(f"Error getting element center: {e}")
                #     # Must use grounding model to get coordinates
                get_coords = False
                try_maximum = 3
                while not get_coords and try_maximum > 0:
                    if not args or not hasattr(args, 'grounding_model') or not args.grounding_model:
                        print(f"Error: grounding_model is required for type action but not available")
                        continue
                    coords = get_coords_from_grounding_model(
                        coords_str, field_description, args.grounding_model, None, observation.get("image", None)
                    )
                    if coords and len(coords) >= 2:
                        coords = coords[:2]
                        closest_item_id, distance = match_coordinates_to_item(coords, id2center, max_distance=50)
                        if closest_item_id is not None:
                            element_id = closest_item_id
                            get_coords = True
                        else:
                            print(f"Could not determine coordinates for: {field_description} Try again...")
                            try_maximum -= 1
                    else:
                        print(f"Could not determine coordinates for: {field_description} Try again...")
                        try_maximum -= 1
                if not get_coords:
                    final_coords = coords
                    if len(final_coords) != 2:
                        final_coords = [0, 0]
                else:
                    element_center = image_processor.get_element_center(element_id) 
                    viewport_size = page.viewport_size
                    final_coords = (element_center[0] * viewport_size["width"], element_center[1] * viewport_size["height"])
                page.mouse.click(final_coords[0], final_coords[1])
                print(f"Clicked at coordinates {final_coords} for element: {field_description}")
                # Clear the field and type the text
                # page.keyboard.press("Control+a")
                for _ in range(50):
                    page.keyboard.press("Delete")
                page.keyboard.type(text)
                page.keyboard.press("Enter")
                page.wait_for_timeout(2000)
                print(f"Typed '{text}' at coordinates {coords} for field: {field_description}")
                
        elif action_type == ActionTypes.SCROLL:
            # Handle scroll action
            direction = response.get("direction", "down")
            reasoning = response.get("reasoning", "")
            
            if direction == "up":
                page.mouse.wheel(0, -500)
            elif direction == "down":
                page.mouse.wheel(0, 500)
            elif direction == "left":
                page.mouse.wheel(-500, 0)
            elif direction == "right":
                page.mouse.wheel(500, 0)
            
            print(f"Scrolled {direction}")

        elif action_type == ActionTypes.WAIT:
            # Handle wait action
            seconds = response.get("seconds", 2.0)
            reasoning = response.get("reasoning", "")
            
            page.wait_for_timeout(int(seconds * 1000))
            print(f"Waited for {seconds} seconds")

        elif action_type == ActionTypes.KEY_PRESS:
            # Handle key press action
            key_comb = response.get("key_comb", "enter")
            reasoning = response.get("reasoning", "")
            
            page.keyboard.press(key_comb)
            print(f"Pressed key: {key_comb}")

        elif action_type == ActionTypes.GOTO_URL:
            # Handle goto URL navigation
            url = response.get("url", "")
            if url:
                try:
                    page.goto(url)
                    if 'twitter' in url:
                        page.click('input[name="text"][autocomplete="username"]')
                        page.fill('input[name="text"][autocomplete="username"]', "8582149622")
                        page.click('button[class="css-175oi2r r-sdzlij r-1phboty r-rs99b7 r-lrvibr r-ywje51 r-184id4b r-13qz1uu r-2yi16 r-1qi8awa r-3pj75a r-1loqt21 r-o7ynqc r-6416eg r-1ny4l3l"]')
                        page.wait_for_timeout(1000)
                        page.fill('input[name="password"][autocomplete="current-password"]', "3129028a.")
                        page.press('input[name="password"][autocomplete="current-password"]', "Enter")
                        page.wait_for_timeout(1000)
                    
                    print(f"Navigated to URL: {url}")
                except Exception as e:
                    print(f"Failed to navigate to {url}: {e}")
            else:
                print("No URL provided for GOTO_URL action")

        elif action_type == ActionTypes.STOP:
            # Handle stop action
            answer = response.get("answer", "Task completed")
            reasoning = response.get("reasoning", "")
            
            print(f"Task finished: {answer}")
            return "DONE"

        else:
            print(f"Unknown action type: {action_type}")
            
        # Clear interaction point for visualization
        if image_processor is not None:
            image_processor.clear_interaction_point()
            
        # Add a small delay between actions
        if response_id < len(responses) - 1:
            page.wait_for_timeout(1000)  # 1 second delay
            
    return page

def match_coordinates_to_item(coords, id2center, max_distance=None, consider_inside_first=True):
    """
    Match coordinates (x, y) to the nearest item in id2center.
    
    Args:
        coords (tuple): The (x, y) coordinates to match.
        id2center (dict): Dictionary mapping IDs to (center_x, center_y, width, height).
        max_distance (float, optional): Maximum distance for a match. If None, no limit.
        consider_inside_first (bool): If True, prioritize items that contain the point.
        
    Returns:
        tuple: (item_id, distance) of the closest item, or (None, None) if no match within max_distance.
    """
    x, y = coords[0], coords[1]
    closest_id = None
    min_distance = float('inf')
    
    # First check if the point is inside any bounding box
    inside_items = []
    if consider_inside_first:
        for item_id, (center_x, center_y, width, height) in id2center.items():
            half_width = width / 2
            half_height = height / 2
            
            # Check if point is inside this bounding box
            if (center_x - half_width <= x <= center_x + half_width and 
                center_y - half_height <= y <= center_y + half_height):
                inside_items.append((item_id, 0))  # Distance is 0 when inside
    
    # If point is inside one or more boxes, return the one with smallest area
    if inside_items:
        if len(inside_items) == 1:
            return inside_items[0]  # Return the only item containing the point
        else:
            # If multiple boxes contain the point, return the smallest one
            smallest_area = float('inf')
            smallest_id = None
            for item_id, _ in inside_items:
                _, _, width, height = id2center[item_id]
                area = width * height
                if area < smallest_area:
                    smallest_area = area
                    smallest_id = item_id
            return smallest_id, 0
    
    # If point isn't inside any box, find the closest box by Euclidean distance
    for item_id, (center_x, center_y, width, height) in id2center.items():
        # Calculate the closest point on the box to the given coordinates
        closest_x = max(center_x - width/2, min(x, center_x + width/2))
        closest_y = max(center_y - height/2, min(y, center_y + height/2))
        
        # Calculate distance to the closest point
        distance = ((x - closest_x) ** 2 + (y - closest_y) ** 2) ** 0.5
        
        if distance < min_distance:
            min_distance = distance
            closest_id = item_id
    
    if max_distance is not None and min_distance > max_distance:
        print(f"No item found within max distance: {max_distance}")
        return None, None
    
    return closest_id, min_distance


def get_action_description(action) -> str:
    """Generate the text version of the predicted actions to store in action history for prompt use.
    Updated to work with the new action structure and ActionTypes enum."""

    action_type = action.get("action_type", "unknown")
    
    if action_type == ActionTypes.CLICK:
        element_id = action.get("element_id", "")
        description = action.get("description", "")
        reasoning = action.get("reasoning", "")
        action_str = f"click(description='{description}', element_id='{element_id}')"
        if reasoning:
            action_str += f" - {reasoning}"
    
    elif action_type == ActionTypes.TYPE:
        element_id = action.get("element_id", "")
        text = action.get("text", "")
        field_description = action.get("field_description", "")
        reasoning = action.get("reasoning", "")
        # Escape content for proper display
        text = text.replace("'", "\\'").replace('"', '\\"').replace("\n", "\\n")
        action_str = f"type(text='{text}', field='{field_description}', element_id='{element_id}')"
        if reasoning:
            action_str += f" - {reasoning}"
    
    elif action_type == ActionTypes.SCROLL:
        direction = action.get("direction", "down")
        reasoning = action.get("reasoning", "")
        action_str = f"scroll(direction='{direction}')"
        if reasoning:
            action_str += f" - {reasoning}"
    
    elif action_type == ActionTypes.WAIT:
        seconds = action.get("seconds", 2.0)
        reasoning = action.get("reasoning", "")
        action_str = f"wait(seconds={seconds})"
        if reasoning:
            action_str += f" - {reasoning}"
    
    elif action_type == ActionTypes.KEY_PRESS:
        key_comb = action.get("key_comb", "enter")
        reasoning = action.get("reasoning", "")
        action_str = f"press_key(key='{key_comb}')"
        if reasoning:
            action_str += f" - {reasoning}"

    elif action_type == ActionTypes.GOTO_URL:
        url = action.get("url", "")
        reasoning = action.get("reasoning", "")
        action_str = f"goto_url(url='{url}')"
        if reasoning:
            action_str += f" - {reasoning}"

    elif action_type == ActionTypes.STOP:
        answer = action.get("answer", "")
        reasoning = action.get("reasoning", "")
        # Escape content for proper display
        answer = answer.replace("'", "\\'").replace('"', '\\"').replace("\n", "\\n")
        action_str = f"finished(answer='{answer}')"
        if reasoning:
            action_str += f" - {reasoning}"
    
    elif action_type == ActionTypes.SELECT:
        element_id = action.get("element_id", "")
        description = action.get("description", "")
        text = action.get("text", "")
        reasoning = action.get("reasoning", "")
        action_str = f"select(description='{description}', element_id='{element_id}', text='{text}')"
        if reasoning:
            action_str += f" - {reasoning}"
    
    else:
        # For any other action types, use the new structure if available
        if "reasoning" in action:
            action_str = f"{action_type}({', '.join([f'{k}={v}' for k, v in action.items() if k not in ['action_type', 'reasoning']])}) - {action.get('reasoning', '')}"
        else:
            # Fallback to old structure
            action_str = f"{action_type}({', '.join([f'{k}={v}' for k, v in action.get('action_inputs', {}).items()])})"
        
    return action_str



