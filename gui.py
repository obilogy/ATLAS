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

import tkinter as tk
from tkinter import filedialog, messagebox
import os
from processor import process_files_in_directory
from pathlib import Path
import sys
# Ensure proper path handling
current_dir = Path(__file__).resolve().parent
sys.path.append(str(current_dir))

class ATLASGui:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("ATLAS")
        self.root.geometry("600x400")
        
        # Configure style
        self.root.configure(bg='#f0f0f0')
        style = {'padx': 10, 'pady': 5, 'bg': '#f0f0f0'}
        
        # Create main frame
        main_frame = tk.Frame(self.root, bg='#f0f0f0')
        main_frame.pack(expand=True, fill='both', padx=20, pady=20)
        
        # Directory selection
        tk.Label(main_frame, text="Select Directory:", **style).pack()
        dir_frame = tk.Frame(main_frame, bg='#f0f0f0')
        dir_frame.pack(fill='x')
        
        self.directory_entry = tk.Entry(dir_frame, width=50)
        self.directory_entry.pack(side='left', padx=5)
        tk.Button(dir_frame, text="Browse", command=self.browse_directory).pack(side='left')
        
        # Screenshot interval input
        tk.Label(main_frame, text="Frame Time (seconds):", **style).pack()
        self.interval_entry = tk.Entry(main_frame, width=20)
        self.interval_entry.pack()
        self.interval_entry.insert(0, "0.1")
        
        # Pixel size input
        tk.Label(main_frame, text="Pixel Size (nm):", **style).pack()
        self.pixel_entry = tk.Entry(main_frame, width=20)
        self.pixel_entry.pack()
        self.pixel_entry.insert(0, "100")
        
        # Maximum Search Track checkbox
        self.max_search_var = tk.BooleanVar()
        self.max_search_var.set(True)  # Default to off
        max_search_frame = tk.Frame(main_frame, bg='#f0f0f0')
        max_search_frame.pack(fill='x', pady=10)
        tk.Checkbutton(
            max_search_frame, 
            text="Maximum Track Selection (enabled by default - see paper for more details)", 
            variable=self.max_search_var,
            bg='#f0f0f0'
        ).pack()
        
        # Process button
        tk.Button(
            main_frame, 
            text="Start Processing",
            command=self.validate_and_process,
            bg='#4CAF50',
            fg='white',
            pady=10
        ).pack(pady=20)
        
    def browse_directory(self):
        folder_selected = filedialog.askdirectory()
        if folder_selected:
            self.directory_entry.delete(0, tk.END)
            self.directory_entry.insert(0, folder_selected)
            
    def validate_and_process(self):
        directory = self.directory_entry.get()
        try:
            interval = float(self.interval_entry.get())
            pixel = float(self.pixel_entry.get())
            max_search = self.max_search_var.get()  # Get checkbox state
            
            if not os.path.isdir(directory):
                messagebox.showerror("Error", "Please select a valid directory")
                return
                
            if interval <= 0 or pixel <= 0:
                messagebox.showerror("Error", "Interval and pixel size must be positive numbers")
                return
            
            # Show confirmation message
            msg = f"Processing will begin with following parameters:\n\n" \
                  f"Directory: {directory}\n" \
                  f"Interval: {interval} seconds\n" \
                  f"Pixel Size: {pixel} nm\n" \
                  f"Maximum Track Selection: {'On' if max_search else 'Off'}\n\n" \
                  f"Continue?"
            
            if messagebox.askyesno("Confirm", msg):
                # Call processing function with the new parameter
                process_files_in_directory(directory, interval, pixel, max_search)
                messagebox.showinfo("Success", "Processing completed successfully!")
                
        except ValueError:
            messagebox.showerror("Error", "Please enter valid numbers for interval and pixel size")
        except Exception as e:
            messagebox.showerror("Error", f"An error occurred: {str(e)}")
            
    def run(self):
        self.root.mainloop()

if __name__ == "__main__":
    app = ATLASGui()
    app.run()