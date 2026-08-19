# A Driving Risk Prediction Framework Integrating Driver Attention and Large Language Models

![overview](/image/overview.png)

## Setting up datasets
* Download BDDA dataset following the instructions on [official websites](http://bdd-data.berkeley.edu/download.html).
* Download DR(eye)VE dataset following the instructions on [official websites](https://aimagelab-legacy.ing.unimore.it/imagelab/page.asp?IdPage=8).
* Download TrafficGaze dataset following the instructions on [huggingface](https://huggingface.co/datasets/springyu/TrafficGaze).
* Download MM-AU dataset following the instructions on [huggingface](https://huggingface.co/datasets/JeffreyChou/MM-AU/tree/main).

---
## Driver Attention Module (DAM)

![DAM](/image/DAM.png)

Modified from [https://github.com/ykotseruba/SCOUT](https://github.com/ykotseruba/SCOUT).

We remove certain parts of the training and inference code for SCOUT and SCOUT+.
If you need these files, please refer to the original GitHub repository.

### Environment Setup
You can find instructions on how to set up the environment [here](/DAM/README.md).

### Training the model
Once you have completed the Deployment Details and made the necessary changes to [/config/DAM.yaml](/DAM/config/DAM.yaml), you can run the following command for training:
```bash
python3 train.py
```

Or, if you want to use a customized config.yaml file for training, run the following command:
```bash
python3 train.py --config_dir /your_config.yaml
```

### Testing the model
Place the config file and model weights in `/your_config`, then run the following command for testing:
```bash
python3 test.py --config_dir /your_config --evaluate
```

If you need to save test images, run the following command:
```bash
python3 test.py --config_dir /your_config --evaluate --save_images
```

### Visualize the results
You can use [get_heatmap.py](/DAM/scripts/get_heatmap.py) to get the visual heatmap of driver attention.
```bash
python3 get_heatmap.py --gazemap_dir /gazemap --rgb_dir /camera_frames --output_dir /your_output
```

### Inference on MM-AU dataset
You must first follow the [steps](/DAM/README.md) before executing the following command:
```bash
python3 MMAU_inference.py --config_dir /your_config --dataset_dir /MM-AU_root
```

---
## Risk Assessment Module (RAM)

![RAM](/image/RAM.png)

Modified from：[https://github.com/monjurulkarim/risky_object](https://github.com/monjurulkarim/risky_object) and [https://github.com/JWFanggit/LOTVS-CAP](https://github.com/JWFanggit/LOTVS-CAP).

We remove most of the training and inference code for AM-Net.
If you need these files, please refer to the original GitHub repository.

You can find instructions on how to set up the environment [here](/RAM/README.md).

### Training the model
Once you have completed the Deployment Details and made the necessary changes to [RAM.yaml](/RAM/config/RAM.yaml), you can run the following command for training:
```bash
python3 train.py --data_dir /your_npz_dir
```

### Testing the model
Place the config file and run the following command for testing:
```bash
python3 test.py --ckpt_file /your_weight --data_dir /your_npz_dir
```

### Visualize the results
You can use the following command to generate a visual risk curve:
```bash
python3 demo.py --ckpt_file /your_weight --npz_dir /your_npz_dir --rgb_dir /MM-AU_root
```

---
## VLM Inference Module (VIM)

![VIM](/image/VIM.png)

You can find instructions on how to set up the environment [here](/VIM/README.md).

### Simple check
You can use the following command to perform inference on a single image and check whether the environment has been set up correctly:
```bash
python3 check.py
```

### Inference
After verifying the path settings for the images and the case base in [demo.py](/VIM/demo.py), you can use the following commands to perform inference with Qwen3-VL and generate a risk report:
```bash
python3 demo.py
```