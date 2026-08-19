# Risk Assessment Module

## Deployment Details for Risk Assessment Module

1. Please organize the MM-AU dataset according to the below structure.
2. Use the following commands to preprocess the data for `AMNet`, including object detection and tracking, feature extraction, and packaging into `.npz` files.
```bash
bash preprocess.sh
```
3. Since `AMNet` and `New_AMNet` require object-level risk labels, which are not provided in MM-AU dataset, we need to use [auto_labeling.py](/VIM/auto_labeling.py) to perform automatic labeling using VLM.
4. After running `process.sh`, `auto_labeling.py` and [MMAU_inference.py](/DAM/scripts/MMAU_inference.py), you can use [exapnd.py](/RAM/feat_extract/expand.py) to package the driver attention saliency maps into these `.npz` files for use in training and testing `New_AMNet`.
```bash
python3 expand.py --npz_dir /your_npz_dir --gazemap_dir /your_DAM_result --output_dir /your_output_dir
```
5. [/sample](/RAM/sample/) contains ready-made .npz samples that can be used to verify the data structure.
6. The weights pre-trained can be found [here (Google Drive)](https://drive.google.com/drive/folders/1SyBW85jrVURa0r6fJiUA36MCs3htqEjq?usp=drive_link).

```
MM-AU # root of your MM-AU
├── CAP-DATA
│   ├── 1
│       ├── 001537
│           ├── images
│               ├── 000001.jpg
│               ├── ......
│   ├── 2
│   ├── ......
│   ├── 62
├── DADA-DATA
│   ├── 1
│       ├── 001
│           ├── images
│               ├── 0001.png
│               ├── ......
│   ├── 2
│   ├── ......
│   ├── 61
```

---
## Result Showcase

![](/image/RAM_result1.png)

![](/image/RAM_result2.png)