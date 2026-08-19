import os
import re
import json
import torch
import pandas as pd
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from qwen_vl_utils import process_vision_info

os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def prepare_inputs_for_vllm(messages, processor):
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs, video_kwargs = process_vision_info(
        messages,
        image_patch_size=processor.image_processor.patch_size,
        return_video_kwargs=True,
        return_video_metadata=True
    )
    mm_data = {}
    if image_inputs is not None:
        mm_data['image'] = image_inputs
    if video_inputs is not None:
        mm_data['video'] = video_inputs

    return {
        'prompt': text,
        'multi_modal_data': mm_data,
        'mm_processor_kwargs': video_kwargs
    }

def predict_accident_type(image, llm, processor):
    print('-> Execute the first stage inference...')
    candidate_list = ['Intersection_and_Right_of_Way_Conflict', 'Speeding_and_Sudden_Braking_Risk', 'Driver_Distraction_and_Misjudgment', 'Occlusion_and_Blind_Spot_Hazard', 'Vehicle_Loss_of_Control_and_Environmental_Failure', 'Sudden_Obstacles_and_Emergency_Evasion']
    
    prompt_text = f"""
        You are an expert traffic accident analyst. Look at these THREE chronological driving frames (Frame t, Frame t+15, and Frame t+30) taken during the PRE-ACCIDENT phase, right before the onset of any collision.

        Allowed Candidate Categories: {candidate_list}

        Task:
        Analyze the progressive temporal changes and spatial trajectories from the ego-vehicle's viewpoint. Predict the single, inevitable traffic accident category DIRECTLY INVOLVING THE EGO-VEHICLE that WILL occur in the next few seconds if no defensive actions are taken.

        Constraints:
        - The impending accident MUST involve the ego-vehicle itself as a primary participant (e.g., ego-vehicle colliding with another actor or losing control).
        - You MUST only select a category that exactly matches one item in the Allowed Candidate Categories list: {candidate_list}, or select "0" if the scene is completely safe. Selecting any other terms is strictly forbidden.
        - Respond STRICTLY in a valid JSON format.
        - DO NOT wrap the output in ```json code blocks.

        Required Output Format (Ensure all string values are enclosed in double quotes):
        {{
            "reason": "A concise one-sentence description of the unfolding pre-crash trajectory or hazardous behavior observed across the three frames.",
            "predicted_type": "The chosen English category from the list, or '0' if safe"
        }}
    """

    pixel_limit = 512 * 512
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image[0], "max_pixels": pixel_limit},
                {"type": "image", "image": image[1], "max_pixels": pixel_limit},
                {"type": "image", "image": image[2], "max_pixels": pixel_limit},
                {"type": "text", "text": prompt_text}
            ]
        }
    ]

    inputs = [prepare_inputs_for_vllm(messages, processor)]
    sampling_params = SamplingParams(temperature=0.0, max_tokens=256, top_k=-1)
    outputs = llm.generate(inputs, sampling_params=sampling_params)
    generated_text = outputs[0].outputs[0].text
    return generated_text

def retrieve_mm_au_cases(predicted_type, case_base_path, k=3):
    print('-> Prepare historical cases...')
    keywords_mapping = {
        'Intersection_and_Right_of_Way_Conflict': ['turning', 'changing lanes', 'red light', 'crossing', 'overtakes', 'turn around', 'give way'],
        'Speeding_and_Sudden_Braking_Risk': ['too fast', 'overspeed', 'decelerates', 'stops suddenly', 'brakes emergently', 'braking distance', 'rear ended'],
        'Driver_Distraction_and_Misjudgment': ['distracted driving', 'inattentive', 'accurate distance'],
        'Occlusion_and_Blind_Spot_Hazard': ['vision is blocked', 'vision is blurred', 'reversing', 'car door'],
        'Vehicle_Loss_of_Control_and_Environmental_Failure': ['out of control', 'tire burst', 'tires fall off', 'pavement', 'friction', 'rainy and snowy'],
        'Sudden_Obstacles_and_Emergency_Evasion': ['animals cross', 'obstacles on the road', 'goods on the truck fall', 'evades']
    }
    
    df = pd.read_csv(case_base_path)
    keywords = keywords_mapping.get(predicted_type, [])
    
    if not keywords or predicted_type == '0' or predicted_type == 0:
        return df[['texts', 'causes', 'measures']].head(k).to_dict(orient='records')
        
    pattern = '|'.join(keywords)
    filtered_df = df[df['texts'].astype(str).str.lower().str.contains(pattern, na=False)]
    if filtered_df.empty:
        filtered_df = df
        
    sampled_df = filtered_df.head(k)
    cases = sampled_df[['texts', 'causes', 'measures']].to_dict(orient='records')
    return cases

def generate_dynamic_prompt(type, case):
    experiential_reference = ""
    if case:
        for i, c in enumerate(case, 1):
            experiential_reference += f"Historical Case {i}:\n"
            experiential_reference += f" - Accident Type: {c.get('texts', 'N/A')}\n"
            experiential_reference += f" - Conflict Cause: {c.get('causes', 'N/A')}\n"
            experiential_reference += f" - Preventive Measure: {c.get('measures', 'N/A')}\n"
    else:
        experiential_reference = "-> No highly relevant historical case found. Rely on your general driving common sense.\n"
    print(f'\n{experiential_reference}\n')

    # Composite Dynamic Prompt
    composite_prompt = f"""
        You are a professional traffic safety analyst. The images depict a PRE-ACCIDENT driving scene.
        The most probable future accident category has already been determined: {type}

        Your task is NOT to infer other accident categories, but to explain how the current scene could evolve into this specific future accident.

        You can use the following historical cases from the MM-AU database as few-shot reference context to align your reasoning:
        {experiential_reference}

        Rules:
        - Do NOT discuss any other accident types or alternative hypothetical paths. Focus 100% on the causal path leading to "{type}".
        - Focus exclusively on the risk evolution from the current pre-accident state to the imminent moment of impact.
        - Use tight phrase fragments. BAN hedging words like "appears to", "seems to", "likely", "probably". State predictions as absolute facts.
        - Apply your In-Context Learning capabilities and Chain-of-Thought (CoT) deduction. Contrast the current visual evidence with the historical cases provided above. 
        
        Required Output Format:
        {{
            "scenario_anomaly_analysis": {{
                "key_actors": "List only the core actors involved in the upcoming threat, separated by commas. No filler words.",
                "trajectory_description": "Describe current pre-crash trajectories projecting into the imminent conflict area. Use concise noun/verb phrases. Max 30 words.",
                "environmental_status": "List environmental risk factors directly amplifying the upcoming crash probability (e.g., 'Snowy road, low visibility'). Max 20 words."
            }},
            "conflict_cause_diagnosis": {{
                "behavioral_failure": "State the imminent, unfolding violation or cognitive failure that WILL directly trigger the specific '{type}' accident. Max 25 words.",
                "causal_logic": "Explain the step-by-step future propagation chain from current frames leading to the inevitable point of impact. Max 35 words."
            }},
            "defensive_safety_recommendations": {{
                "immediate_action": "Start directly with aggressive action verbs. State the last-second evasive maneuver required right now to PREVENT or mitigate this impending collision. Max 15 words.",
                "proactive_mitigation": "Provide defensive driving rules starting with verbs to prevent the vehicle from ever entering this hazardous pre-crash state again. Max 30 words."
            }}
        }}
    """
    return composite_prompt

def generate_risk_report(image, prompt, llm, processor, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(image[0]))[0]
    output_path = os.path.join(output_dir, f"{base_name}_report.txt")
    pixel_limit = 512 * 512
    
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image[0], "max_pixels": pixel_limit},
                {"type": "image", "image": image[1], "max_pixels": pixel_limit},
                {"type": "image", "image": image[2], "max_pixels": pixel_limit},
                {"type": "text", "text": prompt}
            ]
        }
    ]
    
    inputs = [prepare_inputs_for_vllm(messages, processor)]
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=1024,
        top_k=-1
    )
    
    print(f"-> Generating a structured risk assessment report...")
    outputs = llm.generate(inputs, sampling_params=sampling_params)
    generated_text = outputs[0].outputs[0].text
    print(f'\n{generated_text}\n')
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(generated_text)
        
    print(f"-> The report has been successfully saved to {output_path}")
    return generated_text

if __name__ == '__main__':
    current_dir = os.path.dirname(os.path.abspath(__file__))
    case_base = os.path.join(current_dir, "case_base.csv")
    image_frames = [
        os.path.join(current_dir, "000122.jpg"),  # predict t_ai
        os.path.join(current_dir, "000137.jpg"),  # predict t_ai + 15
        os.path.join(current_dir, "000152.jpg")   # predict t_ai + 30
    ]
    output_dir = os.path.join(current_dir, "result")

    checkpoint_path = "Qwen/Qwen3-VL-8B-Instruct-FP8"
    print(f"-> Initializing {checkpoint_path}... ")
    processor = AutoProcessor.from_pretrained(checkpoint_path)
    llm = LLM(
        model=checkpoint_path,
        trust_remote_code=True,
        gpu_memory_utilization=0.75,
        max_model_len=5000,
        enforce_eager=False,
        tensor_parallel_size=torch.cuda.device_count(),
        seed=0
    )

    # Stage 1 Inference
    predicted_type = predict_accident_type(image_frames, llm, processor)
    try:
        parsed_output = json.loads(predicted_type)
        predicted_type_str = parsed_output.get("predicted_type", "Intersection_and_Right_of_Way_Conflict")
        print(f"\n[Stage 1 Prediction Result] {predicted_type_str}")
        print(f"[Reason] {parsed_output.get('reason', '')}")
    except Exception as e:
        print(f"[ERROR] Stage 1 JSON parsing failed; default classes enabled. Error: {e}")
        predicted_type_str = "Intersection_and_Right_of_Way_Conflict"

    if predict_accident_type == 0:
        print("-> No accident detected...")
    else:
        # CBR Search
        cases = retrieve_mm_au_cases(predicted_type_str, case_base)

        # Generate Prompt
        composite_prompt = generate_dynamic_prompt(predicted_type_str, cases)

        # Stage 2 Inference
        report = generate_risk_report(
            image=image_frames, 
            prompt=composite_prompt, 
            llm=llm, 
            processor=processor,
            output_dir=output_dir
        )

        print("-> Save to the case base...")
        causes_text = "N/A"
        measures_text = "N/A"
        try:
            clean_report = re.sub(r'^```json\s*|\s*```$', '', report.strip(), flags=re.IGNORECASE)
            report_json = json.loads(clean_report)

            cause_data = report_json.get("conflict_cause_diagnosis", {})
            causes_text = cause_data.get("causal_logic", "").strip()

            measure_data = report_json.get("defensive_safety_recommendations", {})
            measures_text = measure_data.get("proactive_mitigation", "").strip()
        except Exception as e:
            print(f"[ERROR] JSON parsing failed. Error cause: {e}")

        if os.path.exists(case_base):
            df_base = pd.read_csv(case_base)
        else:
            df_base = pd.DataFrame(columns=["texts", "causes", "measures"])

        new_case_entry = {
            "texts": predicted_type_str,
            "causes": causes_text,
            "measures": measures_text
        }

        df_base = pd.concat([df_base, pd.DataFrame([new_case_entry])], ignore_index=True)
        df_base.to_csv(case_base, index=False, encoding="utf-8")
        print(f"-> The new case has been successfully updated to the case base.\nTotal number of data in the case base: {len(df_base)}")