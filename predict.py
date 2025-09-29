import os
import subprocess
from cog import BasePredictor, Path, Input
import torch
import torchvision.transforms as transforms
from hair_swap import HairFast, get_parser
# You may need to import other components used by HairFast, like 'transforms' for the output

class Predictor(BasePredictor):
    def setup(self):
        """
        Load the model and download all necessary weights.
        This runs once when the model container starts.
        """
        print("Starting HairFastGAN setup...")
        
        # --- 1. Download Weights (Mimic Colab's aria2c downloads) ---
        # Cog's `setup` can run shell commands to download files.
        # We use a single shell script for all downloads to make it cleaner.
        download_script = """
        aria2c --console-log-level=error -c -x 16 -s 16 -k 1M -d pretrained_models/ArcFace -o backbone_ir50.pth https://huggingface.co/AIRI-Institute/HairFastGAN/resolve/main/pretrained_models/ArcFace/backbone_ir50.pth
        aria2c --console-log-level=error -c -x 16 -s 16 -k 1M -d pretrained_models/ArcFace -o backbone_r100.pth https://huggingface.co/AIRI-Institute/HairFastGAN/resolve/main/pretrained_models/ArcFace/backbone_r100.pth
        aria2c --console-log-level=error -c -x 16 -s 16 -k 1M -d pretrained_models/ArcFace -o ir_se50.pth https://huggingface.co/AIRI-Institute/HairFastGAN/resolve/main/pretrained_models/ArcFace/ir_se50.pth
        aria2c --console-log-level=error -c -x 16 -s 16 -k 1M -d pretrained_models/BiSeNet -o face_parsing_79999_iter.pth https://huggingface.co/AIRI-Institute/HairFastGAN/resolve/main/pretrained_models/BiSeNet/face_parsing_79999_iter.pth
        aria2c --console-log-level=error -c -x 16 -s 16 -k 1M -d pretrained_models/BiSeNet -o seg.pth https://huggingface.co/AIRI-Institute/HairFastGAN/resolve/main/pretrained_models/BiSeNet/seg.pth
        aria2c --console-log-level=error -c -x 16 -s 16 -k 1M -d pretrained_models/Blending -o checkpoint.pth https://huggingface.co/AIRI-Institute/HairFastGAN/resolve/main/pretrained_models/Blending/checkpoint.pth
        aria2c --console-log-level=error -c -x 16 -s 16 -k 1M -d pretrained_models/Blending -o checkpoint_old.pth https://huggingface.co/AIRI-Institute/HairFastGAN/resolve/main/pretrained_models/Blending/checkpoint_old.pth
        aria2c --console-log-level=error -c -x 16 -s 16 -k 1M -d pretrained_models/Blending -o checkpoint_old2.pth https://huggingface.co/AIRI-Institute/HairFastGAN/resolve/main/pretrained_models/Blending/checkpoint_old2.pth
        aria2c --console-log-level=error -c -x 16 -s 16 -k 1M -d pretrained_models/FeatureStyleEncoder -o 143_enc.pth https://huggingface.co/AIRI-Institute/HairFastGAN/resolve/main/pretrained_models/FeatureStyleEncoder/143_enc.pth
        aria2c --console-log-level=error -c -x 16 -s 16 -k 1M -d pretrained_models/FeatureStyleEncoder -o 79999_iter.pth https://huggingface.co/AIRI-Institute/HairFastGAN/resolve/main/pretrained_models/FeatureStyleEncoder/79999_iter.pth
        aria2c --console-log-level=error -c -x 16 -s 16 -k 1M -d pretrained_models/FeatureStyleEncoder -o backbone.pth https://huggingface.co/AIRI-Institute/HairFastGAN/resolve/main/pretrained_models/FeatureStyleEncoder/backbone.pth
        aria2c --console-log-level=error -c -x 16 -s 16 -k 1M -d pretrained_models/FeatureStyleEncoder -o psp_ffhq_encode.pt https://huggingface.co/AIRI-Institute/HairFastGAN/resolve/main/pretrained_models/FeatureStyleEncoder/psp_ffhq_encode.pt
        aria2c --console-log-level=error -c -x 16 -s 16 -k 1M -d pretrained_models/PostProcess -o latent_avg.pt https://huggingface.co/AIRI-Institute/HairFastGAN/resolve/main/pretrained_models/PostProcess/latent_avg.pt
        aria2c --console-log-level=error -c -x 16 -s 16 -k 1M -d pretrained_models/PostProcess -o pp_model.pth https://huggingface.co/AIRI-Institute/HairFastGAN/resolve/main/pretrained_models/PostProcess/pp_model.pth
        aria2c --console-log-level=error -c -x 16 -s 16 -k 1M -d pretrained_models/Rotate -o rotate_best.pth https://huggingface.co/AIRI-Institute/HairFastGAN/resolve/main/pretrained_models/Rotate/rotate_best.pth
        aria2c --console-log-level=error -c -x 16 -s 16 -k 1M -d pretrained_models/STAR -o WFLW_STARLoss_NME_4_02_FR_2_32_AUC_0_605.pkl https://huggingface.co/AIRI-Institute/HairFastGAN/resolve/main/pretrained_models/STAR/WFLW_STARLoss_NME_4_02_FR_2_32_AUC_0_605.pkl
        aria2c --console-log-level=error -c -x 16 -s 16 -k 1M -d pretrained_models/ShapeAdaptor -o mask_generator.pth https://huggingface.co/AIRI-Institute/HairFastGAN/resolve/main/pretrained_models/ShapeAdaptor/mask_generator.pth
        aria2c --console-log-level=error -c -x 16 -s 16 -k 1M -d pretrained_models/ShapeAdaptor -o shape_predictor_68_face_landmarks.dat https://huggingface.co/AIRI-Institute/HairFastGAN/resolve/main/pretrained_models/ShapeAdaptor/shape_predictor_68_face_landmarks.dat
        aria2c --console-log-level=error -c -x 16 -s 16 -k 1M -d pretrained_models/StyleGAN -o ffhq.pkl https://huggingface.co/AIRI-Institute/HairFastGAN/resolve/main/pretrained_models/StyleGAN/ffhq.pkl
        aria2c --console-log-level=error -c -x 16 -s 16 -k 1M -d pretrained_models/StyleGAN -o ffhq.pt https://huggingface.co/AIRI-Institute/HairFastGAN/resolve/main/pretrained_models/StyleGAN/ffhq.pt
        aria2c --console-log-level=error -c -x 16 -s 16 -k 1M -d pretrained_models/StyleGAN -o ffhq_PCA.npz https://huggingface.co/AIRI-Institute/HairFastGAN/resolve/main/pretrained_models/StyleGAN/ffhq_PCA.npz
        aria2c --console-log-level=error -c -x 16 -s 16 -k 1M -d pretrained_models/encoder4editing -o e4e_ffhq_encode.pt https://huggingface.co/AIRI-Institute/HairFastGAN/resolve/main/pretrained_models/encoder4editing/e4e_ffhq_encode.pt
        aria2c --console-log-level=error -c -x 16 -s 16 -k 1M -d pretrained_models/sean_checkpoints/CelebA-HQ_pretrained -o latest_net_D.pth https://huggingface.co/AIRI-Institute/HairFastGAN/resolve/main/pretrained_models/sean_checkpoints/CelebA-HQ_pretrained/latest_net_D.pth
        aria2c --console-log-level=error -c -x 16 -s 16 -k 1M -d pretrained_models/sean_checkpoints/CelebA-HQ_pretrained -o latest_net_G.pth https://huggingface.co/AIRI-Institute/HairFastGAN/resolve/main/pretrained_models/sean_checkpoints/CelebA-HQ_pretrained/latest_net_G.pth
        """
        # Execute the download script
        subprocess.run(download_script, shell=True, check=True)
        print("Model weights downloaded.")

        # --- 2. Initialize the Model (Mimic Colab's Python Initialization) ---
        model_args = get_parser()
        # Pass an empty list to parse_args() since Cog handles the arguments via `predict` function
        self.hair_fast = HairFast(model_args.parse_args([]))
        print("HairFastGAN model initialized.")

    def predict(
        self,
        # Cog's Path type is used for file inputs and outputs
        face_path: Path = Input(description="Input image of the person to receive a new hairstyle.", type=Path),
        shape_path: Path = Input(description="Image with the desired hairstyle *shape*.", type=Path),
        color_path: Path = Input(
            description="Image with the desired hair *color*. (Can be the same as shape_path)",
            type=Path
        ),
    ) -> Path:
        """Run a single prediction on the model."""
        
        # --- 3. Run Inference (Mimic Colab's Inference Call) ---
        print(f"Running swap with face: {face_path.name}, shape: {shape_path.name}, color: {color_path.name}")
        
        # The `swap` function expects string paths
        final_tensor = self.hair_fast.swap(
            str(face_path), 
            str(shape_path), 
            str(color_path)
        )
        
        # --- 4. Save Output (Mimic Colab's Output Saving) ---
        output_path = Path("/tmp/final_image.png")
        image_pil = transforms.ToPILImage()(final_tensor)
        image_pil.save(str(output_path))
        
        return output_path