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


import time
from collections import deque
from datetime import datetime
import csv
from scipy.spatial.distance import squareform, pdist
import subprocess
import tifffile
import os
from statistics import mean, stdev
from operator import itemgetter
from deep_sort_realtime.deepsort_tracker import DeepSort 
from deep_sort_realtime.deep_sort.detection import Detection
import numpy as np
import gc
from skimage.morphology import skeletonize 
import cv2 
import pandas as pd 
from scipy.stats import norm
from pathlib import Path 
import torch 
from torchvision.transforms import ToTensor, Compose 
from torchvision import transforms
torch.hub._validate_not_a_forked_repo=lambda a,b,c: True 


from .CustomDataset import CustomDataset
from .UNet import UNet


# ATLAS Detection, Segmentation, and Tracking Pipeline
class ATLAS:
    def __init__(self, file_label, screenshot_interval, root_directory, pixel_size, output_dir=None, max_search=False):
        self.file_label = file_label
        self.screenshot_interval = screenshot_interval
        self.root_directory = root_directory
        self.pixel_size = pixel_size
        self.output_dir = output_dir
        self.max_search = max_search
        self.last_screenshot = time.time()
        self.data = []
        self.video_writer = None
        self.tracked_trajectories = {}
        self.deep_sort_corrected = DeepSort(max_age=2, n_init=5, max_iou_distance=0.7, max_cosine_distance=0.1, nms_max_overlap=0.5, embedder = 'mobilenet', embedder_gpu=True) #Based on the work of Wojke et al. 2017 (https://arxiv.org/abs/1703.07402)
        self.video_file = os.path.join(output_dir, f"{file_label}_video.avi")
        self.data_file = os.path.join(output_dir, f"{file_label}_data.csv")
        os.makedirs(output_dir, exist_ok=True)
        self.cap = None
        self.bbox = None
        self.frame_number = 0
        self.frame_counter = 0
        self.counter_cross = 0
        self.draw_rectangles = True
        self.enable_multiple_branches_check = True
        self.enable_base_length_check = True
        # Load all the custom-trained YOLOv5 models 
        # There is no need to define the YOLOv5 architecture as we are loading it from torch (https://github.com/ultralytics/ultralytics)
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif hasattr(torch, 'backends') and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        # Initialize and load YOLOv5 and UNET models
        # Get the project root directory
        project_root = Path(__file__).parent.parent.parent
        weights_dir = project_root / 'weights'
        cache_path = project_root / 'models' / 'ultralytics_yolov5_master'
        # Initialize YOLOv5 models
        self.yolov5_models = []
        
        for i in range(1, 6):
            weight_path = weights_dir / f'YOLO_II_{i}.pt'
            if not weight_path.exists():
                raise FileNotFoundError(f"Model weights not found at {weight_path}")
                
            model = torch.hub.load(str(cache_path), 'custom', 
                                path=str(weight_path), 
                                force_reload=False,
                                source='local').to(self.device)
            self.yolov5_models.append(model)
        for model in self.yolov5_models:
            model.eval()
        self.unet_model = UNet(n_channels=3, n_classes=1).to(self.device)
        self.unet_model_path = weights_dir / "UNET.pth"
        self.load_unet_model()

    # Filament Detection and Segmentation
    def detect_filaments_yolov5(self, frame):
        """
        Performs YOLOv5 detection with integrated processing pipeline and enhanced centroid visualization.
        Returns detection bundles in format compatible with DeepSort's metadata handling.
        """
        original_height, original_width = frame.shape[:2]
        resized_frame = cv2.resize(frame, (608, 608))
        
        # Create visualization frame
        frame_with_boxes = frame.copy()
        
        # Step 1: Initial YOLO detections
        initial_detections = []
        for model in self.yolov5_models:
            results = model(resized_frame)
            result = results.xywhn[0].cpu().numpy()
            
            for det in result:
                x, y, w, h, conf, cls = det
                if conf > 0.25:
                    x, y, w, h = (x * original_width), (y * original_height), (w * original_width), (h * original_height)
                    initial_detections.append([x - w/2, y - h/2, w, h, conf, cls])

        # Step 2: Edge handling filter
        edge_filtered = []
        untouchable_band = 10
        for det in initial_detections:
            x, y, w, h = det[:4]
            if (x <= untouchable_band or 
                y <= untouchable_band or 
                x + w >= (original_width - untouchable_band) or 
                y + h >= (original_height - untouchable_band)):
                continue
            edge_filtered.append(det)

        # Step 3: NMS
        nms_filtered = []
        edge_filtered = sorted(edge_filtered, key=itemgetter(4), reverse=True)
        while edge_filtered:
            best = edge_filtered.pop(0)
            edge_filtered = [det for det in edge_filtered if self.IoU(best, det) < 0.5]
            nms_filtered.append(best)

        # Step 4: Containment check
        final_detections = []
        for det in nms_filtered:
            keep = True
            for other_det in final_detections:
                if self.IoU(det, other_det) > 0.01:
                    area_det = det[2] * det[3]
                    area_other_det = other_det[2] * other_det[3]
                    if area_det < area_other_det:
                        keep = False
                        break
                    else:
                        final_detections.remove(other_det)
            if keep:
                final_detections.append(det)

        # Step 5: Process each final detection with enhanced visualization
        processed_data = []
        deepsort_input = []
        
        for det_idx, detection in enumerate(final_detections):
            try:
                x, y, w, h = detection[:4]
                confidence = detection[4]
                class_id = detection[5]
                
                # ROI Processing
                x_padded = max(0, int(x) - 5)
                y_padded = max(0, int(y) - 5)
                w_padded = min(original_width - x_padded, int(w) + 10)
                h_padded = min(original_height - y_padded, int(h) + 10)
                
                if w_padded <= 0 or h_padded <= 0:
                    continue
                    
                roi, resize_info = self.resize_segment(
                    frame[y_padded:y_padded + h_padded, x_padded:x_padded + w_padded]
                )
                if roi is None or resize_info is None:
                    continue
                    
                processed_roi, valid = self.process_roi_with_unet(roi)
                if not valid:
                    continue
                    
                reversed_roi = self.reverse_resize_segment(
                    processed_roi, 
                    resize_info, 
                    frame[y_padded:y_padded + h_padded, x_padded:x_padded + w_padded].shape
                )
                if reversed_roi is None:
                    continue

                #cv2.rectangle(frame_with_boxes, (x_padded, y_padded), (x_padded + w_padded, y_padded + h_padded), (0, 255, 128), 2)  # BGR color format: fluorescent green

                contours, _ = cv2.findContours(
                    reversed_roi, 
                    cv2.RETR_EXTERNAL, 
                    cv2.CHAIN_APPROX_SIMPLE
                )
                
                if not contours:
                    continue
                    
                # Process contour and create mask
                longest_contour = max(contours, key=lambda c: cv2.arcLength(c, True))
                longest_contour_adj = longest_contour + np.array([x_padded, y_padded])
                
                contour_mask = np.zeros_like(reversed_roi)
                cv2.drawContours(contour_mask, [longest_contour], -1, (255), thickness=cv2.FILLED)
                contour_mask = self.close_contour_by_connecting_ends(contour_mask, longest_contour)
                
                # Skeletonization
                skeleton = skeletonize(contour_mask > 0).astype(np.uint8)
                
                if self.enable_multiple_branches_check and self.has_multiple_branches(skeleton):
                    self.counter_cross += 1
                    continue
                
                # Initialize length calculations
                base_length = self.measure_skeleton_length(skeleton)*self.pixel_size
                total_length = 0

                # Draw initial contour
                cv2.drawContours(frame_with_boxes, [longest_contour_adj], -1, (0, 255, 255), 1)

                # Calculate original bounding box centroid
                original_centroid = (int(x + w/2), int(y + h/2))
                #print(f"Original centroid for detection {det_idx}: {original_centroid}")

                # Process skeleton based on endpoints and base length
                if base_length >= 500:

                    total_length = base_length

                    # Draw skeleton visualization
                    skeleton_adj = np.zeros_like(frame_with_boxes[:,:,0])
                    roi_slice = skeleton_adj[y_padded:y_padded + h_padded, x_padded:x_padded + w_padded]
                    roi_slice[skeleton > 0] = 255
                    skeleton_points = np.where(skeleton_adj > 0)
                    frame_with_boxes[skeleton_points[0], skeleton_points[1]] = [0, 0, 255]

                    # Process centroids if base length check is enabled
                    if self.enable_base_length_check and base_length >= 2000:
                        # Find and visualize filament midpoint
                        filament_midpoint = self.calculate_filament_midpoint(longest_contour_adj, frame.shape)
                        #print(f"filament midpoint for detection {det_idx}: {filament_midpoint}")

                        # Draw the original bounding box centroid in green
                        cv2.circle(frame_with_boxes, original_centroid, 2, (0, 255, 0), -1)
                        
                        # Draw the filament midpoint in blue if valid
                        if filament_midpoint[0] is not None and filament_midpoint[1] is not None:
                            cv2.circle(frame_with_boxes, 
                                    (int(filament_midpoint[0]), int(filament_midpoint[1])), 
                                    4, (255, 0, 0), -1)

                            # Always use filament midpoint when valid
                            final_coords = [
                                filament_midpoint[0] - w/2,
                                filament_midpoint[1] - h/2,
                                w,
                                h
                            ]
                            #print(f"Detection {det_idx}: Using filament midpoint")
                        else:
                            final_coords = [x, y, w, h]
                            #print(f"Detection {det_idx}: Using original centroid (invalid filament midpoint)")
                    else:
                        final_coords = [x, y, w, h]
                        #print(f"Detection {det_idx}: Using original centroid (base length < 2000 nm)")
                else:
                    final_coords = [x, y, w, h]
                    #print(f"Detection {det_idx}: Using original centroid (invalid endpoints or base length)")

                # Validate final coordinates
                x1 = max(0, min(int(final_coords[0]), original_width - 1))
                y1 = max(0, min(int(final_coords[1]), original_height - 1))
                x2 = max(0, min(int(final_coords[0] + final_coords[2]), original_width))
                y2 = max(0, min(int(final_coords[1] + final_coords[3]), original_height))
                
                if x2 <= x1 or y2 <= y1:
                    continue
                    
                final_coords = [x1, y1, x2 - x1, y2 - y1]
                #cv2.rectangle(frame_with_boxes, (x1, y1), (x2, y2), (0, 255, 128), 2)  # BGR color format: fluorescent green

                # Prepare metadata for DeepSort
                metadata = {
                    'length': total_length/self.pixel_size
                }

                # Add to DeepSort input
                deepsort_input.append(
                    (final_coords, confidence, class_id, metadata)
                )

            except Exception as e:
                print(f"Error processing detection {det_idx}: {e}")
                continue

        return deepsort_input, frame_with_boxes

    # Filament Tracking
    def corrected_deepsort_processing(self, frame, frame_number, detections_with_metadata, frame_with_boxes, batch_size=10):
        """
        Process detections through DeepSort with metadata handling and visualization.
        Maintains metadata through tracking process.
        """
        #print("Starting corrected_deepsort_processing...")

        self.frame_counter += 1

        if self.frame_counter == 20:
            tracks_with_sufficient_data = any(len(self.tracked_trajectories[track_id]) >= 10 
                                            for track_id in self.tracked_trajectories)
            if not tracks_with_sufficient_data:
                #print("No tracks with at least 10 datapoints at the 20th frame, increasing max_iou_distance to 0.8")
                self.deep_sort_corrected.max_iou_distance = 0.8

        if not detections_with_metadata:
            #print("No detections to process.")
            return [], frame_with_boxes

        # Extract and prepare detections for DeepSort format
        raw_detections = []
        metadata_storage = []
        # Beginning of crops and embeds sanitation
        crops = []
        
        for bbox, confidence, class_id, metadata in detections_with_metadata:
            x, y, w, h = map(int, bbox)
            crop = frame[y:y+h, x:x+w]
            
            if crop is not None and crop.size > 0 and crop.shape[0] > 0 and crop.shape[1] > 0:
                raw_detections.append((bbox, confidence, class_id))
                metadata_storage.append(metadata)
                crops.append(crop)

        if not crops:
            #print("No valid crops for embedding.")
            return [], frame_with_boxes

        # Generate embeddings
        all_embeds = []
        resized_crops = []
        
        # Resize crops for embedding
        for crop in crops:
            try:
                resized = cv2.resize(crop, (128, 128))
                resized_crops.append(resized)
            except Exception as e:
                #print(f"Error resizing crop: {e}")
                continue

        if not resized_crops:
            #print("No valid resized crops.")
            return [], frame_with_boxes

        # Process embeddings in batches
        for start in range(0, len(resized_crops), batch_size):
            batch = resized_crops[start:start + batch_size]
            try:
                embeds = self.deep_sort_corrected.embedder.predict(batch)
                all_embeds.extend(embeds)
            except Exception as e:
                #print(f"Error during embedding batch {start // batch_size + 1}: {e}")
                continue
            finally:
                gc.collect()

        if not all_embeds:
            #print("No valid embeddings generated.")
            return [], frame_with_boxes

        if len(all_embeds) != len(raw_detections):
            #print("Mismatch between embeddings and detections count.")
            return [], frame_with_boxes
        # End of crops and embeds sanitation

        # Update tracks with DeepSort
        corrected_tracks = self.deep_sort_corrected.update_tracks(
            raw_detections,
            embeds=all_embeds,
            frame=frame,
            others=metadata_storage
        )

        # Process results into filament data
        new_filament_data_list = []
        for track in corrected_tracks:
            if not track.is_confirmed() or track.time_since_update > 1:
                continue
                
            bbox = track.to_tlwh()
            
            filament_data = {
                "frame": frame_number,
                "filament_id": track.track_id,
                "x": bbox[0] + bbox[2]/2,
                "y": bbox[1] + bbox[3]/2,
                "width": bbox[2],
                "height": bbox[3]
            }
            
            # Get metadata from track
            if track.others:
                filament_data.update({
                    "length": track.others["length"]
                })
                
            new_filament_data_list.append(filament_data)
            
            # Update trajectory
            if track.track_id not in self.tracked_trajectories:
                self.tracked_trajectories[track.track_id] = []
            self.tracked_trajectories[track.track_id].append((
                frame_number, 
                bbox[0] + bbox[2]/2,
                bbox[1] + bbox[3]/2
            ))

        # Save to CSV
        #if new_filament_data_list:
        #    output_dir = 'output_data'
        #    if not os.path.exists(output_dir):
        #        os.makedirs(output_dir)
        #        print(f"Created output directory: {output_dir}")

        #    csv_file = os.path.join(output_dir, f"{self.file_label}_filament_data.csv")
        #    try:
        #        filament_df = pd.DataFrame(new_filament_data_list)
        #        if not os.path.isfile(csv_file):
        #            filament_df.to_csv(csv_file, index=False)
        #        else:
        #            filament_df.to_csv(csv_file, mode='a', header=False, index=False)
        #        print(f"Successfully appended filament data to {csv_file}")
        #    except Exception as e:
        #        print(f"Error saving to CSV: {e}")

        # Draw visualization
        if self.draw_rectangles:
            for filament_data in new_filament_data_list:
                x, y = round(filament_data["x"]), round(filament_data["y"])
                w, h = round(filament_data["width"]), round(filament_data["height"])
                x1, y1, x2, y2 = x - w//2, y - h//2, x + w//2, y + h//2
                
                cv2.rectangle(frame_with_boxes, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame_with_boxes, f"{filament_data['filament_id']}", 
                          (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

                # Draw trajectory
                trajectory = self.tracked_trajectories[filament_data['filament_id']]
                if len(trajectory) > 1:
                    for i in range(len(trajectory) - 1):
                        _, prev_x, prev_y = trajectory[i]
                        _, curr_x, curr_y = trajectory[i + 1]
                        cv2.line(frame_with_boxes, 
                                (round(prev_x), round(prev_y)), 
                                (round(curr_x), round(curr_y)), 
                                (0, 255, 255), 1)

        #print("corrected_deepsort_processing completed.")
        return new_filament_data_list, frame_with_boxes

    # Function to load the UNET model with pre-trained weights and set it to evaluation mode.
    def load_unet_model(self):
        # Now using self.device which is already defined in __init__
        self.unet_model.load_state_dict(torch.load(self.unet_model_path, map_location=self.device))
        self.unet_model.eval()  # Set model to evaluation mode
        #print("UNET model loaded and set to evaluation mode.")

    # Funtion to initialize video writer
    def initialize_video_writer(self, frame):
      fourcc = cv2.VideoWriter_fourcc(*'MJPG')
      frame_rate = 1/self.screenshot_interval
      return cv2.VideoWriter(self.video_file, fourcc, frame_rate, (frame.shape[1], frame.shape[0]))

    # Function to calculate Intersection over Union (IoU) of two bounding boxes
    def IoU(self, det1, det2):
        """
        Parameters
        ----------
        det1 : (x, y, w, h, score, class)
            The first bounding box
        det2 : (x, y, w, h, score, class)
            The second bounding box

        Returns
        -------
        float
            The IoU between the two bounding boxes
        """
        x1, y1, w1, h1, _, _ = det1
        x2, y2, w2, h2, _, _ = det2

        # Calculate the (x, y)-coordinates of the intersection rectangle
        xA = max(x1, x2)
        yA = max(y1, y2)
        xB = min(x1 + w1, x2 + w2)
        yB = min(y1 + h1, y2 + h2)

        # Compute the area of intersection rectangle
        interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)

        # Compute the area of both the prediction and ground-truth rectangles
        boxAArea = w1 * h1
        boxBArea = w2 * h2

        # Compute the intersection over union
        iou = interArea / float(boxAArea + boxBArea - interArea)

        return iou

    # Function to check if a contour is closed
    def is_contour_closed(self, contour):
        return np.array_equal(contour[0], contour[-1])

    # Function to draw a line between the two endpoints of the contour if it's not closed
    def close_contour_by_connecting_ends(self, binary_mask, contour):
        if not self.is_contour_closed(contour):
            # Get the first and last points of the contour
            start_point = tuple(contour[0][0])
            end_point = tuple(contour[-1][0])

            # Draw a line connecting the two endpoints
            cv2.line(binary_mask, start_point, end_point, color=255, thickness=2)  # Thickness can be adjusted
            #print(f"Closed contour by drawing a line between {start_point} and {end_point}.")
        return binary_mask

    # Function to find skeleton midpoint
    def skeleton_midpoint(self, binary_mask):
        #print("Calculating skeleton midpoint...")
        # Skeletonize the binary mask
        skeleton = skeletonize(binary_mask).astype(np.uint8)

        # Find all points in the skeleton
        y_coords, x_coords = np.where(skeleton == 1)
        coordinates = np.column_stack((x_coords, y_coords))

        if len(coordinates) == 0:
            #print("No skeleton points found.")
            return None, None

        # Compute the distance matrix between all skeleton points
        dist_matrix = squareform(pdist(coordinates))
        #print(f"Distance matrix shape: {dist_matrix.shape}")

        # Ensure there are enough points to calculate the longest path
        if len(coordinates) < 2:
            #print("Not enough points to calculate the longest path.")
            return coordinates[0] if len(coordinates) == 1 else (None, None)

        # Find the longest path in the skeleton
        max_dist_index = np.unravel_index(np.argmax(dist_matrix), dist_matrix.shape)
        point1, point2 = coordinates[max_dist_index[0]], coordinates[max_dist_index[1]]

        # Find the midpoint along the longest path
        midpoint_index = (dist_matrix[max_dist_index[0]] + dist_matrix[max_dist_index[1]]) / 2
        midpoint = coordinates[np.argmin(np.abs(midpoint_index - dist_matrix[max_dist_index[0]]))]

        #print(f"Skeleton midpoint: {midpoint}")
        return midpoint[0], midpoint[1]

# Function to find filament midpoint
    def calculate_filament_midpoint(self, contour, frame_shape):
        #print("Calculating filament midpoint...")
        # Create a binary mask from the contour
        mask = np.zeros(frame_shape[:2], dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)

        # Get the skeleton midpoint
        mid_x, mid_y = self.skeleton_midpoint(mask)
        return mid_x, mid_y

# Functions to check for skeleton branches, detect crossings

    def measure_skeleton_length(self, skeleton):
        # Get coordinates of skeleton pixels
        coords = np.array(np.where(skeleton)).T
        if len(coords) == 0:
            return 0
        # Start from first point
        start = tuple(coords[0])
        visited = set([start])
        queue = deque([(start, 0)])  # (point, distance)
        max_distance = 0
        while queue:
            current, dist = queue.popleft()
            max_distance = max(max_distance, dist)
            y, x = current
            # Get all 8-connected neighbors
            for dy, dx in [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]:
                ny, nx = y + dy, x + dx
                if (ny, nx) not in visited and 0 <= ny < skeleton.shape[0] and 0 <= nx < skeleton.shape[1] and skeleton[ny, nx]:
                    visited.add((ny, nx))
                    # Use √2 for diagonal steps, 1 for orthogonal
                    new_dist = dist + (np.sqrt(2) if abs(dy) + abs(dx) == 2 else 1)
                    queue.append(((ny, nx), new_dist))
        
        total_skeleton_pixels = np.sum(skeleton > 0)
        #print(f"Skeleton continuity check - Visited pixels: {len(visited)}, Total skeleton pixels: {total_skeleton_pixels}")
        
        return max_distance

    def has_multiple_branches(self, skeleton):
        #print("Checking for multiple branches in skeleton...")

        # Ensure the image is skeletonized (if not already)
        skeleton = skeletonize(skeleton)

        rows, cols = skeleton.shape
        num_branches = 0

        # Define the 8-connected neighborhood offsets
        neighborhood_offsets = [(-1, -1), (-1, 0), (-1, 1),
                                (0, -1),          (0, 1),
                                (1, -1), (1, 0), (1, 1)]

        for y in range(1, rows - 1):
            for x in range(1, cols - 1):
                if skeleton[y, x] == 1:
                    # Count the number of neighbors that are part of the skeleton
                    neighbor_count = 0
                    for dy, dx in neighborhood_offsets:
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < rows and 0 <= nx < cols and skeleton[ny, nx] == 1:
                            neighbor_count += 1
                    
                    # If there are more than 2 neighbors, it's a branch point
                    if neighbor_count > 2:
                        num_branches += 1
                    else:
                        # Further check in 3x3 neighborhood to ensure no indirect branches
                        extended_offsets = [(-2, -2), (-2, -1), (-2, 0), (-2, 1), (-2, 2),
                                            (-1, -2),                          (-1, 2),
                                            ( 0, -2),                          ( 0, 2),
                                            ( 1, -2),                          ( 1, 2),
                                            ( 2, -2), ( 2, -1), ( 2, 0), ( 2, 1), ( 2, 2)]
                        extended_neighbor_count = 0
                        for dy, dx in extended_offsets:
                            ny, nx = y + dy, x + dx
                            if 0 <= ny < rows and 0 <= nx < cols and skeleton[ny, nx] == 1:
                                extended_neighbor_count += 1
                        if extended_neighbor_count > 2:
                            num_branches += 1

        #print(f"Number of branches: {num_branches}")
        return num_branches > 1

# UNET utility functions
    def resize_segment(self, segment, target_width=160, target_height=80):
        if segment.size == 0 or target_width == 0 or target_height == 0:
            #print("Invalid segment size or target dimensions.")
            return None, None  # Or handle this case as appropriate

        scale_width = target_width / segment.shape[1]
        scale_height = target_height / segment.shape[0]
        scale = min(scale_width, scale_height)
        new_width = round(segment.shape[1] * scale)
        new_height = round(segment.shape[0] * scale)
        resized_segment = cv2.resize(segment, (new_width, new_height), interpolation=cv2.INTER_AREA)

        delta_w = target_width - new_width
        delta_h = target_height - new_height
        top, bottom = delta_h // 2, delta_h - (delta_h // 2)
        left, right = delta_w // 2, delta_w - (delta_w // 2)
        padded_resized_segment = cv2.copyMakeBorder(
            resized_segment, top, bottom, left, right, cv2.BORDER_CONSTANT, value=[0, 0, 0])

        # Return additional information for reversing this process
        resize_info = {'scale': scale, 'padding': (top, bottom, left, right), 'original_shape': segment.shape}
        return padded_resized_segment, resize_info

    def reverse_resize_segment(self, segment, resize_info, target_shape):
        # Remove padding
        top, bottom, left, right = resize_info['padding']
        unpadded_segment = segment[top:segment.shape[0]-bottom, left:segment.shape[1]-right]
        # In reverse_resize_segment, just before the cv2.resize call
        if unpadded_segment.size == 0:
            #print("Unpadded segment is empty, cannot resize.")
            return None
        # Reverse the resizing based on the stored scale
        original_shape = resize_info['original_shape']
        
        reversed_segment = cv2.resize(unpadded_segment, (original_shape[1], original_shape[0]), interpolation=cv2.INTER_AREA)
        
        return reversed_segment

    def process_roi_with_unet(self, roi):
        if roi is None or roi.size == 0:
            return None, False

        # Resize and preprocess the ROI
        roi_resized, _ = self.resize_segment(roi)
        transform = transforms.Compose([transforms.ToTensor()])
        dataset = CustomDataset([roi_resized], transform=transform)
        roi_preprocessed = dataset[0].unsqueeze(0).to(self.device)

        with torch.no_grad():
            predicted_mask = self.unet_model(roi_preprocessed * 255)  # Ensure model expects [0, 255] range
            predicted_probs = torch.sigmoid(predicted_mask).squeeze().cpu().numpy()

        # Convert probabilities to a binary mask
        predicted_probs_scaled = (predicted_probs * 255).astype(np.uint8)
        _, binary_mask = cv2.threshold(predicted_probs_scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        return binary_mask, True

# Functions to process frames
    def process_frame(self, frame, last_two_frames=None):
        """
        Process a single frame through detection and tracking pipeline.
        The last_two_frames parameter is maintained for backward compatibility but not used.
        """
        if not frame.any():
            return None

        detections_with_metadata, frame_with_yolo_vis = self.detect_filaments_yolov5(frame)
        filament_data_list, frame_with_boxes = self.corrected_deepsort_processing(
            frame, 
            self.frame_number, 
            detections_with_metadata, 
            frame_with_yolo_vis  # Pass the frame with YOLO visualizations
        )

        # Store results
        for filament_data in filament_data_list:
            self.data.append(filament_data)

        # Initialize video writer if needed
        if self.video_writer is None:
            self.video_writer = self.initialize_video_writer(frame_with_boxes)

        self.video_writer.write(frame_with_boxes)

        return frame_with_boxes

    def read_frame(self):
        if self.cap is not None and self.cap.isOpened():
            ret, frame = self.cap.read()
            if frame is not None:
                return ret, frame #print("Video frame shape:", frame.shape)
            return False, None
        elif self.tiff_stack is not None:
            if self.tiff_frame_idx < len(self.tiff_stack):
                frame = self.tiff_stack[self.tiff_frame_idx]
                self.tiff_frame_idx += 1
                # Ensure the frame has 3 dimensions, even for grayscale images
                if len(frame.shape) == 2:
                    frame = frame.reshape(frame.shape[0], frame.shape[1], 1)
                #print("TIFF frame shape:", frame.shape)
                return True, frame
            else:
                return False, None
        else:
            raise ValueError("No video or TIFF stack is loaded")

    def process_video_file(self, video_path, output_dir):
        self.cap = cv2.VideoCapture(video_path)
        self.frame_process_times = []  # List to store time taken for processing each frame

        while True:
            ret, frame = self.read_frame()
            if not ret:
                break

            start_time = time.time()  # Start time for frame processing
            frame_with_boxes = self.process_frame(frame, None)
            end_time = time.time()  # End time for frame processing

            processing_time = end_time - start_time
            self.frame_process_times.append(processing_time)

            if frame_with_boxes is not None:
                cv2.imshow('Filament Tracker', frame_with_boxes)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            self.frame_number += 1  # Increment frame number

        self.cap.release()
        cv2.destroyAllWindows()

        # Calculate and save metrics
        if self.frame_process_times:
            avg_processing_time = mean(self.frame_process_times)
            std_processing_time = stdev(self.frame_process_times)
            #print(f"Average processing time per frame: {avg_processing_time:.10f} s")
            #print(f"Standard deviation of processing time per frame: {std_processing_time:.10f} s")
            self.save_metrics_to_summary(video_path, avg_processing_time, std_processing_time, output_dir)

        # Save data to CSV
        data_df = pd.DataFrame(self.data)
        self.data_file = os.path.join(output_dir, f"{os.path.splitext(os.path.basename(video_path))[0]}_data.csv")
        data_df.to_csv(self.data_file, index=False)

    def process_tiff_file(self, tiff_files):
        folder_name = os.path.basename(os.path.dirname(tiff_files[0]))
        self.data_file = os.path.join(self.output_dir, f"{folder_name}_data.csv")
        
        self.tiff_stack = np.stack([tifffile.imread(tiff_file) for tiff_file in tiff_files], axis=0)
        self.tiff_frame_idx = 0
        self.frame_shape = self.tiff_stack[0].shape[:2]

        # Convert the TIFF stack to 8-bit
        self.tiff_stack_8bit = self.convert_tiff_stack(self.tiff_stack)

        while True:
            ret, frame = self.read_frame()
            if not ret:
                break

            #self.log_to_csv(self.frame_number, 'Processing frame', f'Processing frame {self.tiff_frame_idx - 1}')
            #self.log_to_csv(self.frame_number, 'Frame shape', f'Frame shape: {frame.shape}')

            # Normalize the frame and convert it to uint8 format
            frame = ((frame / frame.max()) * 255).astype(np.uint8)

            # Convert grayscale frame to 3-channel frame
            if frame.shape[2] == 1:
                frame = np.repeat(frame, 3, axis=2)

            # Check if the frame is valid before processing
            if frame is None or frame.size == 0:  # Add a check for empty frames
                self.log_to_csv(self.frame_number, 'Empty frame encountered', 'Skipping empty frame')
                continue

            frame_with_boxes = self.process_frame(frame, None)

            if frame_with_boxes is not None:
                cv2.imshow('Particle Tracker', frame_with_boxes)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            self.frame_number += 1  # Increment frame number

        self.tiff_stack = None
        cv2.destroyAllWindows()

        data_df = pd.DataFrame(self.data)
        data_df.to_csv(self.data_file, index=False)

    def convert_tiff_stack(self, tiff_stack):
        print("Original TIFF stack shape:", tiff_stack.shape)

        if len(tiff_stack.shape) == 3:  # Grayscale
            tiff_stack = tiff_stack.reshape(-1, tiff_stack.shape[1], tiff_stack.shape[2])
        elif len(tiff_stack.shape) == 4:  # Color
            tiff_stack = tiff_stack.reshape(-1, tiff_stack.shape[1], tiff_stack.shape[2], tiff_stack.shape[3])

        tiff_stack_8bit = cv2.normalize(tiff_stack, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        #print("New TIFF stack shape:", tiff_stack_8bit.shape)
        return tiff_stack_8bit

    # Function to save processing time metrics
    def save_metrics_to_summary(self, video_name, avg_time, std_time, output_dir):
        # Extract the base name of the video file and append '_pt.csv' for the summary file
        summary_filename = os.path.splitext(os.path.basename(video_name))[0] + '_pt.csv'
        summary_file = os.path.join(output_dir, summary_filename)

        # Check if the summary file exists, if not create it with headers
        if not os.path.exists(summary_file):
            with open(summary_file, 'w') as f:
                f.write("Movie Name,Average Processing Time,Standard Deviation\n")

        # Append the data to the summary file
        with open(summary_file, 'a') as f:
            f.write(f"{video_name},{avg_time},{std_time}\n")

    # Function to communicate with R
    def run_r_script(self, rscript_path, file_label, root_directory):
        try:
            # Replace this with the path to your Rscript executable
            rscript_exe = "C:\\Program Files\\R\\R-4.1.2\\bin\\Rscript.exe"
            output = subprocess.check_output([rscript_exe, rscript_path, file_label, str(self.pixel_size), str(self.screenshot_interval), str(self.root_directory), str(int(self.max_search))], stderr=subprocess.STDOUT, universal_newlines=True)
            #print("R script output:")
            #print(output)
        except subprocess.CalledProcessError as e:
            print("Error running R script:")
            print(e.output)