Particle Similarity Engine
A transformer-based workflow for learning particle representations, visualizing predictions, and analyzing emergent structure through unsupervised clustering.

Overview
This project trains a custom transformer model on a curated set of particle-level features. The model learns to reconstruct categorical quantum-number–like attributes, producing a dense embedding for each particle at every transformer layer. These embeddings are then used to visualize true vs. predicted particle attributes, evaluate reconstruction quality, and cluster particles layer-by-layer to reveal emergent structure. The pipeline is fully automated: training produces all intermediate layer outputs, and downstream scripts consume these files directly.

Components
1. Training (main.py)
The training script builds and optimizes a transformer model that operates on particle feature vectors. Key elements: ParticleEncoder projection, TransformerEncoder layers, custom multi-term loss, saving intermediate layers, and final output file. All filenames are written to saved_files.txt.

2. Prediction Visualization (eval.py)
Loads the final saved model output, reconstructs the particle table, computes reconstruction error, and plots true vs predicted attribute tables.

3. Layer-wise Clustering (clustering.py)
Loads all layer files, extracts embeddings, normalizes them, runs KMeans with silhouette-based k selection, groups particle names, and builds a comparison table showing cluster evolution across layers.

Project Structure
Particle-Similarity-Engine/
  main.py
  eval.py
  clustering.py
  saved_files.txt
  layerX_output_dYYY.pt
  particle_model_output.pt
  requirements.txt
  README.md

Running the Pipeline
python main.py
python eval.py
python clustering.py

Requirements
pip install -r requirements.txt

What This Project Demonstrates
Custom neural architecture design, transformer-based representation learning, structured data encoding, multi-objective loss engineering, automated saving of intermediate activations, visualization of model behavior, and unsupervised clustering of learned embeddings.

Future Extensions
Compare clusters to known particle families, add dimensionality reduction, train on larger datasets, explore anomaly detection using embedding distances.
