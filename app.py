
import streamlit as st
from datasets import load_dataset
import pandas as pd
import io
from PIL import Image
import plotly.express as px

# Set the page title
st.set_page_config(page_title="AI-Generated Image Detector", layout="wide")

@st.cache_data
def load_data():
    """Loads the dataset from Hugging Face and converts it to a pandas DataFrame."""
    dataset = load_dataset("OwensLab/CommunityForensics-Small", split="train")
    return dataset.to_pandas()

def main():
    """Main function to run the Streamlit app."""
    st.title("AI-Generated Image Detector")

    # Load the dataset
    with st.spinner("Loading dataset..."):
        df = load_data()

    st.success("Dataset loaded successfully!")

    # Summary Statistics
    st.subheader("Summary Statistics")
    label_counts = df["label"].value_counts()
    real_count = label_counts.get(0, 0)
    ai_count = label_counts.get(1, 0)

    col1, col2 = st.columns(2)
    col1.metric("Real Images", f"{real_count:,}")
    col2.metric("AI-generated Images", f"{ai_count:,}")

    # Bar chart of generator models
    ai_df = df[df['label'] == 1]
    model_counts = ai_df['model_name'].value_counts().nlargest(15)

    fig = px.bar(
        model_counts,
        x=model_counts.index,
        y=model_counts.values,
        title="Top 15 Generator Model Distribution",
        labels={'index': 'Model Name', 'y': 'Number of Images'}
    )
    st.plotly_chart(fig, use_container_width=True)

    # Image classifier
    st.subheader("Classify Your Own Image")
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True)

        # Pre-trained model inference
        with st.spinner("Classifying..."):
            # Note: This is a placeholder for a real model.
            # In a real-world scenario, you would load a fine-tuned model.
            import torch
            import torchvision.models as models
            import torchvision.transforms as transforms

            # Load pre-trained ResNet18 model
            model = models.resnet18(pretrained=True)
            model.eval()

            # Preprocess the image
            preprocess = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            input_tensor = preprocess(image)
            input_batch = input_tensor.unsqueeze(0)

            with torch.no_grad():
                output = model(input_batch)

            # For this dataset, we can assume that a higher output from a generic
            # ImageNet model might indicate a more "natural" or "real" image.
            # This is a simplification and not a robust detection method.
            prediction = "likely Real" if torch.max(output) > 0 else "likely AI-generated"

            st.success(f"Prediction: {prediction}")


    # Sidebar filters
    st.sidebar.header("Filters")
    filter_label = st.sidebar.selectbox("Filter by Label", ["All", "Real", "AI-generated"])

    # Filter by label
    if filter_label == "Real":
        filtered_df = df[df["label"] == 0]
    elif filter_label == "AI-generated":
        filtered_df = df[df["label"] == 1]
    else:
        filtered_df = df

    # Filter by generator model if AI-generated is selected
    if filter_label == "AI-generated":
        model_names = ["All"] + sorted(filtered_df["model_name"].unique().tolist())
        filter_model = st.sidebar.selectbox("Filter by Generator Model", model_names)
        if filter_model != "All":
            filtered_df = filtered_df[filtered_df["model_name"] == filter_model]

    st.subheader("Filtered Images")

    # Random image button
    if st.button("Show another example"):
        filtered_df = filtered_df.sample(n=8, random_state=None)

    st.write(f"Showing {len(filtered_df)} images.")

    # Image gallery display
    cols = st.columns(4)
    for i, row in enumerate(filtered_df.head(8).itertuples()):
        with cols[i % 4]:
            image = Image.open(io.BytesIO(row.image_data))
            st.image(image, caption=f"Label: {'AI' if row.label == 1 else 'Real'}", use_column_width=True)

            # Expander for metadata
            with st.expander("Image Details"):
                st.write(f"**Model Name:** {row.model_name}")
                st.write(f"**Prompt:** {row.prompt}")
                st.write(f"**Resolution:** {row.resolution}")


if __name__ == "__main__":
    main()
