import os
import re
import cv2
import json
import torch
import logging
import pandas as pd
import argparse
import numpy as np
from tqdm import tqdm
from PIL import Image
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from qwen_vl_utils import process_vision_info

os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("auto_labeling.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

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

def parse_benchmark_txt(txt_path):
    """
    Parsing Benchmark Text Files to Extract Timestamps and Text Descriptions
    """
    parsed_data = []
    if not os.path.exists(txt_path):
        raise FileNotFoundError(f"-> Failed to load {txt_path}...")
        
    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(' ')
            if len(parts) >= 5:
                t_ai_part = parts[4].split(',')
                t_ai_val = float(t_ai_part[0])
                
                first_text_chunk = t_ai_part[1] if len(t_ai_part) > 1 else ""
                remaining_text = " ".join(parts[5:])
                full_text_desc = f"{first_text_chunk} {remaining_text}".strip()
                
                parsed_data.append([
                    parts[0],       # video_id
                    int(parts[1]),  # label
                    int(parts[2]),  # start_frame
                    int(parts[3]),  # end_frame
                    t_ai_val,       # t_ai
                    full_text_desc  # texts
                ])
                
    return pd.DataFrame(
        parsed_data, 
        columns=['video_id', 'label', 'start_frame', 'end_frame', 't_ai', 'description']
    )

def get_frame_path(image_dir, frame_num):
    """
    Safe Frame Path Search (Compatible with 4-digit and 6-digit pad-zero formats)
    """
    for fname in os.listdir(image_dir):
        try:
            if int(os.path.splitext(fname)[0]) == frame_num:
                return os.path.join(image_dir, fname)
        except ValueError:
            continue
    return None

def draw_bboxes_and_get_candidates(img_path, frame_num, df_csv):
    """
    Draw a bounding box on the original image, and return a list of all valid Track IDs for that frame.
    """
    img = cv2.imread(img_path)
    if img is None:
        return None, []
        
    df_frame = df_csv[df_csv['frame'] == frame_num]
    candidate_ids = []
    
    for _, row in df_frame.iterrows():
        track_id = int(row['track_id'])
        if track_id == -1:
            continue
            
        candidate_ids.append(track_id)
        
        x1, y1, x2, y2 = int(row['x1']), int(row['y1']), int(row['x2']), int(row['y2'])
        label_name = str(row['label'])
        
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text = f"ID: {track_id} | {label_name}"
        cv2.putText(img, text, (x1, max(y1 - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
    unique_candidates = sorted(list(set(candidate_ids)))
    return img, unique_candidates

def process_clip(image_dir, npz_path, video_id_str, start_frame, end_frame, label, t_ai, description, processor, llm, debug):
    """
    Automatic Clip Frame Marking
    """
    if label == 0:
        logger.info(f"[Safe Clip]: {video_id_str} | The .txt label is 0, so all items are automatically categorized as 0.")
        return

    csv_path = os.path.join(image_dir, "..", f"detections_{start_frame}_{end_frame}.csv")
    if not os.path.exists(csv_path):
        logger.warning(f"[Skipped] Failed to load {csv_path}...")
        return
        
    df_csv = pd.read_csv(csv_path)

    offsets = [15, 10, 5, 0]
    target_frame = None
    img_raw_path = None
    annotated_img = None
    candidate_list = []

    for offset in offsets:
        potential_frame = int(t_ai + offset)
        
        if potential_frame > end_frame:
            continue
            
        path = get_frame_path(image_dir, potential_frame)
        if path is None:
            continue
            
        img_ann, candidates = draw_bboxes_and_get_candidates(path, potential_frame, df_csv)
        if img_ann is not None and len(candidates) > 0:
            target_frame = potential_frame
            img_raw_path = path
            annotated_img = img_ann
            candidate_list = candidates
            break

    if target_frame is None or not candidate_list:
        logger.warning(f"[Failed and skipped]: {video_id_str} | No valid BBox or usable image data was found in the range from t_ai+15 to t_ai.")
        return

    safe_folder_name = video_id_str.replace('/', '_') + f"_{start_frame}_{end_frame}"
    clip_debug_dir = os.path.join(debug, safe_folder_name)
    os.makedirs(clip_debug_dir, exist_ok=True)

    out_path = os.path.join(clip_debug_dir, f"tai_frame_{target_frame}_hd.jpg")
    cv2.imwrite(out_path, annotated_img)

    prompt_text = f"""You are an expert traffic accident analyst. Look at this high-resolution driving frame taken at the exact onset of a potential anomaly.
    Certain traffic participants are annotated with green bounding boxes and labeled as 'ID: <number>'.

    Accident Description: "{description}"

    Allowed Candidate IDs: {candidate_list}

    Task:
    Identify which single ID from the Allowed Candidate IDs list is the primary risky object causing or directly involved in the described accident scene.
    If none of the objects in the candidate list are responsible, or if the scene within the boxes appears perfectly safe, select 0.

    Constraints:
    - You MUST only select an ID that exists in the Allowed Candidate IDs list: {candidate_list}, or select 0. Selecting any other ID is strictly forbidden.
    - Respond STRICTLY in a valid JSON format.
    - DO NOT wrap the output in ```json code blocks.

    Required Output Format:
    {{
    "reason": "A concise one-sentence description of the risky behavior observed from the chosen ID.",
    "risky_track_id": <the chosen integer ID from the list, or 0 if safe>
    }}"""

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": out_path},
                {"type": "text", "text": prompt_text}
            ]
        }
    ]

    inputs = [prepare_inputs_for_vllm(messages, processor)]
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=256,
        top_k=-1,
    )
    
    outputs = llm.generate(inputs, sampling_params=sampling_params)
    generated_text = outputs[0].outputs[0].text
    
    risky_track_id = 0
    reason = "None"
    try:
        cleaned_text = generated_text.strip()
        if cleaned_text.startswith("```json"):
            cleaned_text = cleaned_text[7:]
        if cleaned_text.endswith("```"):
            cleaned_text = cleaned_text[:-3]
        res_json = json.loads(cleaned_text.strip())
        risky_track_id = int(res_json.get("risky_track_id", 0))
        reason = res_json.get("reason", "")
    except Exception as e:
        logger.error(f"[ERROR] Failed to parse the model's JSON output: {e}. Original text: {generated_text}")

    logger.info(f"[Positive Sample]: {video_id_str}_{start_frame}_{end_frame} | Final Keyframe: {target_frame} | [List of Candidate IDs]: {candidate_list} | [Result]: ID={risky_track_id}, Reason={reason}")

    if risky_track_id > 0 and os.path.exists(npz_path):
        try:
            with np.load(npz_path, allow_pickle=True) as npz_data:
                feature = npz_data['feature']
                detection = npz_data['detection']
                vid_id = npz_data['vid_id']
                toa = npz_data['toa']

            detection_updated = np.copy(detection)
            num_frames = end_frame - start_frame + 1
            
            updated_count = 0
            start_update = max(start_frame, int(t_ai) - 10)
            for f_num in range(start_update, end_frame + 1):
                t = f_num - start_frame
                if 0 <= t < num_frames:
                    for obj_idx in range(30):
                        if int(detection_updated[t, obj_idx, 0]) == risky_track_id:
                            detection_updated[t, obj_idx, 5] = 1.0
                            updated_count += 1
            
            np.savez_compressed(npz_path, feature=feature, detection=detection_updated, vid_id=vid_id, toa=toa)
            logger.info(f"[.npz label updated successfully] The risk label for object ID {risky_track_id} on {updated_count} time-series nodes has been successfully overwritten to 1.0.")
        except Exception as e:
            logger.error(f"[ERROR] An error occurred while writing to {npz_path}: {e}")
    else:
        if risky_track_id == 0:
            logger.info(f"-> This clip has been determined to be safe, the .npz label will not be overwritten.")
        else:
            logger.warning(f"[ERROR] No corresponding .npz file was found for this video; unable to populate the label: {npz_path}...")

def process_txt(path, processor, llm, root_dir, output_dir, debug):
    logger.info(f"-> Loading {path}...")
    df_benchmark = parse_benchmark_txt(path)
    logger.info(f"-> Loaded successfully. A total of {len(df_benchmark)} video clips are waiting to be processed.")

    for idx, row in tqdm(df_benchmark.iterrows(), total=len(df_benchmark), desc="Overall Progress"):
        video_id_str = row['video_id']  
        start_f = row['start_frame']
        end_f = row['end_frame']
        label_val = row['label']
        t_ai = row['t_ai']
        description = row['description']
        
        accident_type, folder_name = video_id_str.split('/')
        
        chosen_dataset = None
        for dataset_name in ["CAP-DATA", "DADA-DATA"]:
            potential_dir = os.path.join(root_dir, dataset_name, accident_type, folder_name, "images")
            if os.path.exists(potential_dir):
                chosen_dataset = dataset_name
                break
                
        if chosen_dataset is None:
            continue
            
        video_root_dir = os.path.join(root_dir, chosen_dataset, accident_type, folder_name)
        image_dir = os.path.join(video_root_dir, "images")

        npz_path = os.path.join(output_dir, chosen_dataset, accident_type, folder_name, f"clip_{start_f}_{end_f}.npz")

        process_clip(image_dir, npz_path, video_id_str, start_f, end_f, label_val, t_ai, description, processor, llm, debug)
        
    logger.info(f"-> Finish {path}\n")

if __name__ == '__main__':
    checkpoint_path = "Qwen/Qwen3-VL-8B-Instruct-FP8"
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

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_dir', type=str, default='/media/wayne/27CD255760735841/MMAU-expand', help='Path to MM-AU dataset')
    parser.add_argument('--output_dir', default='/media/wayne/27CD255760735841/MMAU-RGB/', type=str, help='Path to output folder')
    parser.add_argument('--debug_dir', default='/media/wayne/27CD255760735841/MMAU_Debug', type=str, help='Path to debug folder')
    args = parser.parse_args()

    os.makedirs(args.debug_dir, exist_ok=True)

    process_txt('/home/wayne/Desktop/Thesis_code/RAM/config/mini_test.txt', processor, llm, args.dataset_dir, args.output_dir, args.debug_dir)
    process_txt('/home/wayne/Desktop/Thesis_code/RAM/config/mini_training.txt', processor, llm, args.dataset_dir, args.output_dir, args.debug_dir)
    process_txt('/home/wayne/Desktop/Thesis_code/RAM/config/mini_val.txt', processor, llm, args.dataset_dir, args.output_dir, args.debug_dir)
    process_txt('/home/wayne/Desktop/Thesis_code/RAM/config/full_training.txt', processor, llm, args.dataset_dir, args.output_dir, args.debug_dir)
    process_txt('/home/wayne/Desktop/Thesis_code/RAM/config/full_val.txt', processor, llm, args.dataset_dir, args.output_dir, args.debug_dir)
    process_txt('/home/wayne/Desktop/Thesis_code/RAM/config/full_test_5s.txt', processor, llm, args.dataset_dir, args.output_dir, args.debug_dir)
    process_txt('/home/wayne/Desktop/Thesis_code/RAM/config/full_test_4s.txt', processor, llm, args.dataset_dir, args.output_dir, args.debug_dir)
    process_txt('/home/wayne/Desktop/Thesis_code/RAM/config/full_test_2s.txt', processor, llm, args.dataset_dir, args.output_dir, args.debug_dir)