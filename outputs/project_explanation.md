# Project explanation

Diabetic retinopathy is damage to retinal blood vessels associated with diabetes. Clinicians grade photographs from 0 (no DR) to 4 (proliferative DR). Because these grades are ordered, a prediction of 4 for a true 0 is more serious than a nearby mistake. The project therefore reports quadratic weighted kappa alongside accuracy and macro-F1.

The pipeline reads the labeled APTOS CSV, checks the class distribution, crops dark borders, resizes every image to a fixed cached size, and enhances local contrast. It makes one stratified split and reuses it for every architecture. The custom CNN learns convolutional features from scratch; ResNet-18 and EfficientNet-B0 start from ImageNet features. Training uses augmentation only for the training set, mixed precision on CUDA, and early stopping on validation kappa.

To read the results, first compare validation kappa during model selection, then inspect the held-out test result once. Curves reveal underfitting when both losses remain high and overfitting when training loss falls while validation loss rises. Confusion matrices show which neighboring grades are confused, and per-class F1 is important because grade 3 is rare. Grad-CAM is an interpretation aid, not proof that the model used clinically valid lesions. The system is a screening aid only, not a medical diagnosis.
