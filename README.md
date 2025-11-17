---
title: AI-Generated Image Detector
emoji: 🖼️
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: 1.31.1
app_file: app.py
pinned: false
---

# AI-Generated Image Detector

This Streamlit app is designed to explore the `OwensLab/CommunityForensics-Small` dataset, which contains a collection of real and AI-generated images. The app provides a set of tools to visualize and analyze the dataset, as well as a feature to classify your own images using a pre-trained model.

## How to Use the App

1.  **Summary Statistics:** The app starts by displaying summary statistics of the dataset, including the total number of real and AI-generated images, and a bar chart showing the distribution of the top 15 generator models.

2.  **Filter the Dataset:** You can use the filters in the sidebar to narrow down the images displayed in the gallery. You can filter by:
    *   **Label:** Choose to display "All", "Real", or "AI-generated" images.
    *   **Generator Model:** If you select "AI-generated", you can further filter by the specific generator model used to create the images.

3.  **Image Gallery:** The main section of the app displays a gallery of images based on your filter selections. You can click the "Show another example" button to view a new random set of images.

4.  **Image Details:** For each image in the gallery, you can click on the "Image Details" expander to view metadata, such as the generator model, the prompt used to create the image, and its resolution.

5.  **Classify Your Own Image:** You can upload your own image using the file uploader. The app will then use a pre-trained ResNet18 model to classify the image as "likely Real" or "likely AI-generated".

## What Insights Users Can Get

This app allows users to gain a better understanding of the differences between real and AI-generated images. By exploring the dataset and using the classification tool, users can:

*   **Identify Common Patterns:** Users can observe the common characteristics of images created by different generator models.
*   **Understand Model Bias:** The distribution of generator models can provide insights into which models are most commonly used to create AI-generated images.
*   **Test Their Own Images:** Users can test their own images to see if they are likely to be real or AI-generated, which can be useful for content verification.
