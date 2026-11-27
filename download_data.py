"""Download the UCI HAR dataset into ./data and print a short summary.

    python download_data.py

The other scripts also download the data automatically on first use, so this
step is optional. If the download is blocked on your network, download the zip
manually from https://archive.ics.uci.edu/dataset/240 , unzip it (including the
inner "UCI HAR Dataset.zip") into ./data, and run this script again.
"""
from src.data import describe, download, prepare_data

if __name__ == "__main__":
    root = download()
    print(describe(prepare_data(root)))
