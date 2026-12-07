# Post Training Optimization Tool V3

## Getting started

This is the V3 version of the VOXReality Post-training optimization tool made by CERTH.
Note that V3 does not include all functionalities made available with V1 and V2 versions, rather being complementary to them.

The tool (cli_v6.py) allows the user to conduct post-training optimization on the VOXReality NaVQA model, demonstrating our developed SVD-Synthesis concept presented in VOXReality D4.2 deliverable document, together with our automated compression-parameters selection mechanism based on gradient-free optimization.

For the optimization to be conducted, a small evaluation dataset needs to be provided, which we also include in this repo.
Note that, the user has to manually replace the paths inside the /validation/vqa_data.json to reflect his/her local paths.
We recommend the use of a simple Notepad++ -like text editor with "find and replace all" functionality.

The tool supports the monitoring of its progress via mlflow. Initiate mlflow before executing the tool using the provided (Win_start_mlflow.bat).
After the optimization finishes and the tool has found, given its provided budget, its best possible svd-configuration, the model can be further quantized and exported locally.
In this repo, we also include another tool (test_navqa_model.py) to actually infer and visually test the compressed, exported model.

## How to run

First, you need to have created a Python virtual environment that includes all used libraries and packages.
To ease this, we provide the 'requirements.txt' file including all dependencies apart from PyTorch.
This is due to the unique way PyTorch is being installed, via its official website (https://pytorch.org/get-started/locally/).

All arguments available for the main tool (cli_v6.py) are:
* "--arch", default='blip_vqa', help="Select the architecture of the target model: ['blip_vqa']."
* "--model", default='voxreality/navqa', help="If it is a local path it will load it, else downloads it from HF."
* "--device", default='cuda:0' if torch.cuda.is_available() else 'cpu', help="If not set, it automatically choses the 1st GPU, if available."
* "--svd_components", required=True, help="A file to save or load the svd components of the model."
* "--export_path", required=True, help="The folder to save the exported model."
* "--dataset_config_yaml", required=True, help="The path to the dataset configuration file, suitable for your model."
* "--seed", default=5, type=int, help="The seed for all involved RNGs. Keep it constant for experiments' reproducibility."
* "--budget", default=2000, type=int, help="Number of optimization epochs."
* "--target_ratio", default=0.2, type=float, help="Target compression ratio in (0.1=Low comp., 0.9=High comp.)."
* "--quantize", default=True, type=str2bool, help="If enabled, it quantizes the exported model to FP16."
* "--RRi_low", default=0, type=float, help="The lowest individual matrix Reduction Rate."
* "--RRi_high", default=0.9, type=float, help="The highest individual matrix Reduction Rate."
* "--sigma", default=0, type=float, help="Affects the 'step' with which the optimizer changes the optimized values. 0=Automatic to (RRi_high-RRi_low)/4."
* "--n_val", default=64, type=int, help="Number of validation samples."
* "--batch_size", default=64, type=int, help="Batch size."
* "--save_every_new_best", default=False, type=str2bool, help="If enabled, it exports the model and its RRs every time it finds a new best."

All arguments available for the model testing tool (test_navqa_model.py) are:
* "--sample_id", default=1, type=int, help="The ID of the sample to test."
* "--dataset_config_yaml", required=True, help="The path to the dataset configuration file, suitable for your model."
* "--export_path", required=True, help="The folder where the model has been exported in (config and processor files)."
* "--model_pt", required=True, help="The path to the model .pt file"
* "--deterministic_answer", default=True, type=str2bool, help="If enabled, the model will always return its most probable answer."
* "--process_the_answer", default=False, type=str2bool, help="If enabled, it also uses the service post-process function to 'beautify' the answer."
* "--show_image", default=True, type=str2bool, help="If enabled, a window pops up showing the test-image."
* "--seed", default=5, type=int, help="The seed for all involved RNGs. Keep it constant for experiments' reproducibility."
* "--device", default='cuda:0' if torch.cuda.is_available() else 'cpu', help="If not set, it automatically choses the 1st GPU, if available."
