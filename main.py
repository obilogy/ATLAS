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

import os
import sys
from pathlib import Path

# Add src directory to Python path
src_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(src_dir))

from components.ATLAS import ATLAS
from components.DoubleConv import DoubleConv
from components.UNet import UNet
from components.CustomDataset import CustomDataset
from processor import process_files_in_directory

if __name__ == "__main__":
    root_directory = os.path.normpath(input("Enter the root directory containing the video files or TIFF stacks: ").strip())
    screenshot_interval = float(input("Enter the screenshot interval in seconds (e.g. 0.1): ").strip())
    pixel_size = float(input("Enter the pixel size in nm (e.g. 100): ").strip())
    process_files_in_directory(root_directory, screenshot_interval, pixel_size)