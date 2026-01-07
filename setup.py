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

from setuptools import setup, find_packages

setup(
    name="ATLAS",
    version="0.1.0",
    description="Automated Tracking of Learned Atlas Structures, doi:",
    author="Sebastian Duno-Miranda",
    author_email="sebastian.duno-miranda@uvm.edu",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.7",
    install_requires=[
        "torch>=1.7.0",
        "numpy>=1.24.2",
        "opencv-python>=4.8.0.74",
        "opencv-contrib-python>=4.8.0.74",
        "pandas>=2.2.2",
        "scipy>=1.10.1",
        "deep-sort-realtime>=1.3.2",
        "torch>=2.0.0+cu118",
        "torchvision>=0.15.1+cu118"
    ]
)