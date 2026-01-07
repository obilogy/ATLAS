#Automated Tracking of Learned Actin Structures (ATLAS)
#Copyright (C) 2025  Sebastian Duno-Miranda, David Warshaw and Shane Nelson.

#This program is free software: you can redistribute it and/or modify
#it under the terms of the GNU Affero General Public License as published by
#the Free Software Foundation, either version 3 of the License, or
#any later version.

#This program is distributed in the hope that it will be useful,
#but WITHOUT ANY WARRANTY; without even the implied warranty of
#MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#GNU Affero General Public License for more details.

#You should have received a copy of the GNU Affero General Public License
#along with this program.  If not, see <https://www.gnu.org/licenses/.

import glob
import os
import time
from tqdm import tqdm
from pathlib import Path
from components.ATLAS import ATLAS
from components.DoubleConv import DoubleConv
from components.UNet import UNet
from components.CustomDataset import CustomDataset

# Function to process multiple files in a given directory
def process_files_in_directory(root_directory, screenshot_interval, pixel_size, max_search):
    import logging
    from datetime import datetime
    
    checkpoint_path = os.path.join(root_directory, 'checkpoint.txt')
    log_path = 'processing.log'
    last_processed = ''

    # Handle restart options if previous logs exist
    if os.path.exists(checkpoint_path) or os.path.exists(log_path):
        restart_choice = input("Previous processing logs found. Enter 'fresh' for a fresh start, or 'resume' to continue from last checkpoint: ").strip().lower()
        
        if restart_choice == 'fresh':
            archive_dir = os.path.join(root_directory, 'log_archives')
            os.makedirs(archive_dir, exist_ok=True)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            
            if os.path.exists(checkpoint_path):
                os.rename(checkpoint_path, os.path.join(archive_dir, f'checkpoint_{timestamp}.txt'))
            if os.path.exists(log_path):
                os.rename(log_path, os.path.join(archive_dir, f'processing_{timestamp}.log'))
        elif restart_choice == 'resume':
            if os.path.exists(checkpoint_path):
                with open(checkpoint_path, 'r') as f:
                    last_processed = f.read().strip()
        else:
            raise ValueError("Invalid choice. Please enter either 'fresh' or 'resume'")

    logging.basicConfig(filename=log_path, level=logging.INFO, 
                       format='%(asctime)s - %(message)s')

    # Process AVI files
    avi_files = glob.glob(os.path.join(root_directory, '*.avi'))
    for avi_file in avi_files:
        if last_processed and avi_file <= last_processed:
            logging.info(f"Skipping already processed AVI file: {avi_file}")
            continue

        try:
            file_label = os.path.splitext(os.path.basename(avi_file))[0]
            logging.info(f"Processing AVI file: {file_label}")
            
            output_folder = os.path.join(root_directory, "output", file_label)
            os.makedirs(output_folder, exist_ok=True)
            
            tracker = ATLAS(file_label, screenshot_interval, root_directory, 
                          pixel_size=pixel_size, output_dir=output_folder, max_search=max_search)
            tracker.process_video_file(avi_file, output_folder)
            
            project_root = Path(__file__).parent.parent
            rscript_path = project_root / 'scripts' / 'R_msd_analysis.R'
            tracker.run_r_script(rscript_path, file_label, root_directory)
            
            with open(checkpoint_path, 'w') as f:
                f.write(avi_file)
            logging.info(f"Completed processing: {file_label}")
            
        except Exception as e:
            logging.error(f"Error processing {avi_file}: {e}")
            raise

    # Process TIFF stacks
    subdirectories = [d for d in os.listdir(root_directory) 
                     if os.path.isdir(os.path.join(root_directory, d)) and d != "output"]
    
    for subdir in subdirectories:
        subdir_path = os.path.join(root_directory, subdir)
        if last_processed and subdir_path <= last_processed:
            logging.info(f"Skipping already processed directory: {subdir_path}")
            continue

        try:
            tiff_files = sorted(glob.glob(os.path.join(subdir_path, '*.[tT][iI][fF]*')))
            
            if tiff_files:
                file_label = os.path.basename(subdir_path)
                logging.info(f"Processing TIFF stack: {file_label}")
                
                output_folder = os.path.join(root_directory, "output", file_label)
                os.makedirs(output_folder, exist_ok=True)
                
                tracker = ATLAS(file_label, screenshot_interval, root_directory, 
                             pixel_size=pixel_size, output_dir=output_folder, max_search=max_search)
                tracker.process_tiff_file(tiff_files)
                
                project_root = Path(__file__).parent.parent
                rscript_path = project_root / 'scripts' / 'R_msd_analysis.R'
                tracker.run_r_script(rscript_path, file_label, root_directory)
                
                with open(checkpoint_path, 'w') as f:
                    f.write(subdir_path)
                logging.info(f"Completed processing: {file_label}")
                
        except Exception as e:
            logging.error(f"Error processing {subdir_path}: {e}")
            raise
            
    logging.info("Processing completed successfully")