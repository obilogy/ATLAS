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

############################################################
#please choose files and folders names of reasonable length#
############################################################
.libPaths("C:/Users/sebas/Documents/R/win-library/4.1")
# Load required packages
library(ggplot2)
library(gridExtra)
library(zoo)
library(stringr)
library(dplyr)

args <- commandArgs(trailingOnly=TRUE) #these are coming from the Python side
print("Command line arguments:")
for (i in seq_along(args)) {
  print(paste("Argument", i, ":", args[i]))
}
file_label <- args[1] 

pixel_size_nm <- as.numeric(args[2])

timeperframe <- as.numeric(args[3])

###########
#Functions#
###########

calc.msd = function (x, y) {
  msd.list = vector('numeric', length(x)/2)
  for(lag in 1:(length(x)/2)) { 
    msd.list[lag] = sqrt(mean(diff(x, lag)^2 + diff(y, lag)^2, na.rm=T))
  }
  return(msd.list)
}

base_path <- paste0(args[4], "/output/")

setwd(base_path)

input_csv <- paste0(base_path, file_label, "/",
                    file_label, "_data.csv")

library(readr)
data <- read_csv(input_csv)


############################################################################
#Get data ready and create placeholders to store the output of the analysis#
############################################################################

max_search <- as.logical(as.numeric(args[5]))  # Convert "1"/"0" to TRUE/FALSE

# Set whether to use peak frame approach based on max_search parameter
use_maximum_track_search <- max_search

# Extract the X, Y, and filament_id columns
# Load required data
X <- data$x
Y <- data$y
filament_id <- data$filament_id
frame_number <- data$frame
filament_length <- data$length

# Initial data summary
print("Initial data summary:")
print(paste("Total number of data points:", length(X)))
print(paste("Frame range:", min(frame_number), "to", max(frame_number)))

# Identify peak frame within analysis window (1 to n-9)
if (use_maximum_track_search) {
  # Peak frame approach
  n <- max(frame_number)
  analysis_end <- n - 9
  frame_counts <- table(frame_number[frame_number <= analysis_end])
  peak_frame <- as.numeric(names(frame_counts)[which.max(frame_counts)])
  print(paste("Peak frame:", peak_frame))
  
  reference_tracks <- unique(filament_id[frame_number == peak_frame])
} else {
  # All tracks approach
  reference_tracks <- unique(filament_id)
}

# Calculate track lengths
track_lengths <- sapply(reference_tracks, function(id) {
  length(unique(frame_number[filament_id == id]))
})

# Apply 10-frame persistence threshold
valid_tracks <- reference_tracks[track_lengths >= 10]
valid_ids <- as.character(valid_tracks)

# Print analysis results
print("\nPersistence Analysis Results:")
print("Track length distribution:")
print(table(track_lengths))
print(paste("\nTracks persisting ???10 frames:", length(valid_tracks)))

# Initialize required vectors and lists for downstream analysis
d.run.traj <- c()
alpha.run.traj <- c()
filament_id.traj <- c()
filament_length_vector <- numeric(length(valid_ids))
names(filament_length_vector) <- valid_ids


for(id in valid_ids) {
  # Extract the X, Y, and filament_length values for the current filament_id
  x <- X[filament_id == id] * pixel_size_nm
  y <- Y[filament_id == id] * pixel_size_nm
  fl <- filament_length[filament_id == id] * pixel_size_nm
  
  # Check if x, y, or fl are factor variables and skip if they are
  if(is.factor(x) || is.factor(y) || is.factor(fl)) next
  
  # Remove any NA values from x, y, and fl
  x <- x[!is.na(x)]
  y <- y[!is.na(y)]
  fl <- fl[!is.na(fl) & fl > 0]
  
  # Skip if there are less than 10 data points
  if(length(x) < 10 || length(y) < 10) next # || length(fl) < 10)
  
  # Calculate quantiles and IQR
  Q1 <- quantile(fl, .25, na.rm = TRUE)
  Q3 <- quantile(fl, .75, na.rm = TRUE)
  IQR <- Q3 - Q1

  # Ensure IQR is not NA
  if (!is.na(IQR) && IQR != 0) {
    fl <- fl[fl > (Q1 - 1.5 * IQR) & fl < (Q3 + 1.5 * IQR)]
  }
  mean_length <- mean(fl, na.rm = TRUE)
  
  filament_length_vector[id] <- mean_length
  
  t = 1:(length(x)/2)/(1/timeperframe)
  m <- calc.msd(x, y)
  
  # Constants
  epsilon <- .Machine$double.eps  # Smallest representable positive number
  
  # Check if there are non-positive values in t and m
  # Replace non-positive values with epsilon
  t[t <= 0] <- epsilon
  m[m <= 0] <- epsilon
  
  # Now take the log
  l.t <- log(t)
  l.m <- log(m^2)
  
  # Calculate the velocity from MSD(tau)~v^2t^2 (see sqrt in calc.msd()) and 
  #append it to d.run.traj vector
  d.run.traj <- c(d.run.traj, lm(m~t)$coefficients[2])
  
  # Add the current filament_id to the filament_id.traj vector
  filament_id.traj <- c(filament_id.traj, id)
  
  # Calculate the Alpha exponent and append it to alpha.run.traj vector
  alpha.run.traj <- c(alpha.run.traj, lm(l.m~l.t)$coefficients[2])

  
  #############
  #End of loop#
  #############
}

# Filter the d.run.traj and alpha.run.traj vectors based on alpha.run.traj > 1
d.run.traj.filtered <- d.run.traj[alpha.run.traj > 1]
alpha.run.traj.filtered <- alpha.run.traj[alpha.run.traj > 1]
filament_id.traj.filtered <- filament_id.traj[alpha.run.traj > 1]

######################################
#Generate summary csv files and plots#
######################################

csv_file <- paste0(base_path, file_label, "/",
                   file_label, "_msd_analysis.csv")

# Create a data.frame with filament_id, velocities, alpha and average filament length
filament_velocities_df <- data.frame("filament_id" = filament_id.traj.filtered, 
                                     "Individual_velocities" = d.run.traj.filtered, 
                                     "Alpha" = alpha.run.traj.filtered, 
                                     "Average_Filament_Length" = filament_length_vector[filament_id.traj.filtered])

# Write the filament_velocities_df to the csv file
write.table(filament_velocities_df, csv_file, row.names = FALSE, col.names = c("filament_id", "Individual_velocities", "Alpha", "Average_Filament_Length"), append = TRUE, sep = ",")

# Write the summary statistics to the csv file
write.table(data.frame("Mean_Velocity" = mean(d.run.traj.filtered, na.rm = TRUE), 
                       "Velocity_SD" = sd(d.run.traj.filtered, na.rm = TRUE), 
                       "Number_of_Tracks" = length(d.run.traj.filtered),
                       "Fraction_Moving" = sum(alpha.run.traj.filtered > 1, na.rm = TRUE) / length(alpha.run.traj) * 100,
                       "Filament_Length_Mean" = mean(filament_length_vector[filament_id.traj.filtered], na.rm = TRUE),
                       "Filament_Length_SD" = sd(filament_length_vector[filament_id.traj.filtered], na.rm = TRUE)), 
            csv_file, row.names = FALSE, 
            col.names = c("Mean_Velocity", "Velocity_SD", "Number_of_Tracks", "Fraction_Moving", 
                          "Filament_Length_Mean", "Filament_Length_SD"), 
            append = TRUE, sep = ",")


#############################################
# Plot #1 Velocity #
#############################################
# Check if the dataframe is empty
if(nrow(filament_velocities_df) > 0) {
  # Calculate the mean and standard deviation
  mean_velocity <- mean(filament_velocities_df$Individual_velocities)
  sd_velocity <- sd(filament_velocities_df$Individual_velocities)
  
  # Calculate fraction moving
  fraction_moving <- sum(alpha.run.traj.filtered > 1) / length(alpha.run.traj) * 100
  
  # Set binwidth based on the distribution's standard deviation
  binwidth <- sd_velocity/4
  
  # Get the maximum count for the histogram
  hist_data <- ggplot_build(ggplot(filament_velocities_df, aes(x = Individual_velocities)) + 
                              geom_histogram(binwidth = binwidth))$data[[1]]
  max_count <- max(hist_data$count)
  
  # Create histogram with kernel density overlay
  plot_velocity_histogram <- ggplot(filament_velocities_df, aes(x = Individual_velocities)) +
    # Histogram layer
    geom_histogram(binwidth = binwidth, 
                   fill = "blue", 
                   color = "black", 
                   alpha = 0.5) +
    # Density layer
    geom_density(aes(y = ..density.. * (max_count/max(..density..))), 
                 color = "blue", 
                 linewidth = 1.2) +
    # Title
    labs(
      title = "Velocity Measurements",
      subtitle = paste0("Mean Velocity: ", round(mean_velocity, 2), " nm/s",
                        ", Velocity SD: ", round(sd_velocity, 2), " nm/s",
                        ", Fraction Moving: ", round(fraction_moving, 2), "%"),
      x = "Velocity (nm/s)", 
      y = "Count"
    ) +
    # Integer breaks for y-axis
    scale_y_continuous(breaks = function(x) seq(0, max(x), by = max(1, round(max(x)/5)))) +
    # Theme
    theme_minimal() +
    theme(
      plot.title = element_text(size = 24, face = "bold", hjust = 0.5),
      plot.subtitle = element_text(size = 14, hjust = 0.5),
      axis.title = element_text(size = 20, face = "bold"),
      axis.text = element_text(size = 16),
      panel.grid.minor = element_blank(),
      panel.border = element_rect(color = "black", fill = NA, size = 0.5),
      plot.margin = margin(t = 20, r = 20, b = 20, l = 20, unit = "pt")
    )
  
} else {
  # Create an empty plot if there's no data
  plot_velocity_histogram <- ggplot() +
    geom_blank() +
    labs(
      title = "Velocity Measurements",
      x = "Velocity (nm/s)", 
      y = "Count"
    ) +
    annotate("text", x = 0, y = 0,
             label = "No velocity data available",
             size = 6, fontface = "bold") +
    theme_minimal() +
    theme(
      plot.title = element_text(size = 24, face = "bold", hjust = 0.5),
      axis.title = element_text(size = 20, face = "bold"),
      axis.text = element_text(size = 16)
    )
}


###############################################
#Plot #2 Detected filament length distribution#
###############################################

# Create a data.frame with all filament lengths
all_filament_lengths_df <- data.frame("Filament_ID" = names(filament_length_vector),
                                      "Filament_Length" = filament_length_vector)

# Specify the name for the new CSV file
all_filament_lengths_csv_file <- paste0(base_path, file_label, "/", file_label, "_all_filament_lengths.csv")

# Write the all_filament_lengths_df to the new CSV file
write.table(all_filament_lengths_df, all_filament_lengths_csv_file, row.names = FALSE,
            col.names = c("Filament_ID", "Filament_Length"), sep = ",")

# Convert Filament_ID to numeric and filter out undesired lengths
all_filament_lengths_df <- all_filament_lengths_df %>%
  mutate(Filament_ID = as.numeric(as.character(Filament_ID))) %>%
  filter(is.finite(Filament_Length),
         !is.na(Filament_Length),
         Filament_Length > 0) %>%
  group_by(Filament_ID) %>%
  filter(all(Filament_Length > 0)) %>%
  summarise(Filament_Length = mean(Filament_Length), .groups = "drop")

# Further filter the dataframe right before plotting to exclude undesired values
plot_df <- all_filament_lengths_df %>%
  filter(!is.infinite(Filament_Length),
         !is.na(Filament_Length),
         Filament_Length > 0)

# Check if there are any valid filament lengths
if (nrow(plot_df) > 0) {
  # Calculate statistics
  mean_filament_length <- mean(plot_df$Filament_Length)
  sd_filament_length <- sd(plot_df$Filament_Length)
  median_filament_length <- median(plot_df$Filament_Length)
  
  # Set binwidth based on the distribution's standard deviation
  binwidth <- sd_filament_length/4
  
  # Get the maximum count for the histogram
  hist_data <- ggplot_build(ggplot(plot_df, aes(x = Filament_Length)) + 
                              geom_histogram(binwidth = binwidth))$data[[1]]
  max_count <- max(hist_data$count)
  
  # Create histogram
  plot_length_histogram <- ggplot(plot_df, aes(x = Filament_Length)) +
    geom_histogram(binwidth = binwidth, 
                   fill = "steelblue", 
                   color = "black", 
                   alpha = 0.7) +
    # Density
    geom_density(aes(y = ..density.. * (max_count/max(..density..))), 
                 color = "blue", 
                 linewidth = 1.2) +
    # Title
    labs(
      title = "Length Measurements",
      subtitle = paste0("Mean Length: ", round(mean_filament_length, 2), " nm",
                        ", Length SD: ", round(sd_filament_length, 2), " nm"),
      x = "Filament Length (nm)",
      y = "Count"
    ) +
    # Integer breaks for y-axis
    scale_y_continuous(breaks = function(x) seq(0, max(x), by = max(1, round(max(x)/5)))) +
    # Theme
    theme_minimal() +
    theme(
      plot.title = element_text(size = 24, face = "bold", hjust = 0.5),
      plot.subtitle = element_text(size = 14, hjust = 0.5),
      axis.title = element_text(size = 20, face = "bold"),
      axis.text = element_text(size = 16),
      panel.grid.minor = element_blank(),
      panel.border = element_rect(color = "black", fill = NA, size = 0.5),
      plot.margin = margin(t = 20, r = 20, b = 20, l = 20, unit = "pt")
    )
  
} else {  # In case there are no valid filament lengths
  plot_length_histogram <- ggplot() +
    geom_blank() +
    labs(
      title = "Length Measurements",
      x = "Filament Length (nm)", 
      y = "Count"
    ) +
    annotate("text", x = 0, y = 0, 
             label = "No Filament Lengths Available",
             size = 6, fontface = "bold") +
    theme_minimal() +
    theme(
      plot.title = element_text(size = 24, face = "bold", hjust = 0.5),
      axis.title = element_text(size = 20, face = "bold"),
      axis.text = element_text(size = 16),
      plot.margin = margin(t = 20, r = 20, b = 20, l = 20, unit = "pt")
    )
}

#############
#Wrapping up#
#############

# Create an empty list to store the plots
plot_list <- list()

# Add each plot to the list if it exists
if (exists("plot_velocity_histogram")) {
  plot_list[["plot_velocity_histogram"]] <- plot_velocity_histogram
}

if (exists("plot_length_histogram")) {
  plot_list[["plot_length_histogram"]] <- plot_length_histogram
}

# Determine the layout of the multi-panel plot based on the number of plots
num_plots <- length(plot_list)
ncol <- ifelse(num_plots <= 2, 1, 2)
nrow <- ceiling(num_plots / ncol)

# Create the multi-panel plot
multi_panel_plot <- do.call(gridExtra::grid.arrange, c(plot_list, ncol = ncol, nrow = nrow))

# Get the current date and time
timestamp <- Sys.time()

# Format the timestamp as a string suitable for a filename
timestamp_str <- format(timestamp, "%Y%m%d_%H%M%S")

# Save the plot
ggsave(filename = paste0(timestamp_str, file_label, "_multi_panel_plot.pdf"),
       plot = multi_panel_plot,
       device = "pdf",
       width = 11,
       height = 9.5)