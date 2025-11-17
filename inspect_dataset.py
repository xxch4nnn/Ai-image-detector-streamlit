
from datasets import load_dataset

try:
    # Load the dataset
    dataset = load_dataset("NYUAD-ComNets/NYUAD_AI-generated_images_detector")

    # Print dataset information
    print(dataset)

    # Print the features of the training split
    if 'train' in dataset:
        print("\nFeatures of the 'train' split:")
        print(dataset['train'].features)

except Exception as e:
    print(f"An error occurred: {e}")
