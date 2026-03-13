import torch



def lateral_3classes_classification_logic(label_probs: torch.Tensor, classification_threshold: float) -> torch.Tensor:
    # exclusive class idx id is 0 for both label tasks
    # - limb pure: no movement
    # - limb mixed: no limb
    exclusive_class_idx = 0 
    return single_exclusion_classification_logic(
        label_probs,
        exclusive_class_idx,
        classification_threshold,
        n_classes=3
    )

def lateral_4classes_classification_logic(label_probs: torch.Tensor, classification_threshold: float) -> torch.Tensor:
    # exclusive class idx id is 0: no movement
    exclusive_class_idx = 0 
    return single_exclusion_classification_logic(
        label_probs,
        exclusive_class_idx,
        classification_threshold,
        n_classes=4
    )


def single_exclusion_classification_logic(
        label_probs: torch.Tensor, 
        exclusive_class_idx :int, 
        classification_threshold: float, 
    ) -> torch.Tensor:
    
    n_classes = label_probs.shape[1]
    
    # Creates an encoding (list object) with all 0s, except for the exclusion class
    exclusive_class_encoding = [0] * n_classes
    exclusive_class_encoding[exclusive_class_idx] = 1
    
    # Translate probabilities to classification one-hot encoding
    classifications = (label_probs > classification_threshold).int()
    
    # Find all entries with at least one possitve classfication
    mask_poss_classification_entries = (classifications == 1).any(dim=1)

    idx_highest_prob = torch.argmax(label_probs, dim=1)   # shape [B], wehre B is the nubmer of batches
   
    # Creates a mask along the first dim (batches) to find entries where the exclusive class has the highest probablity
    exclusive_class_highest_prob_mask = (idx_highest_prob == exclusive_class_idx)   

    # If a window has a higher probabiltiy for the exlcusive class (no movement/no limb) than any other class, classify only the exclusive class
    exclusive_class_mask = exclusive_class_highest_prob_mask & mask_poss_classification_entries
    classifications[exclusive_class_mask] = torch.tensor(exclusive_class_encoding, dtype=classifications.dtype, device=label_probs.device)

    # If a window has a higher probabiltiy for any other class than the exlcusive class (no movement/no limb), ensure the exclusive class is not classified
    other_classes_mask = ~exclusive_class_highest_prob_mask & mask_poss_classification_entries
    classifications[other_classes_mask, exclusive_class_idx] = 0

    return classifications


def multilabel_classification_logic_with_zero_class(
        label_probs: torch.Tensor, 
        classification_threshold: float,
):
        classifications = (label_probs > classification_threshold).int()
        zero_class_mask = (classifications == 0).all(dim=1)
        zero_clas_classifications = zero_class_mask.int().unsqueeze(1)
        return torch.cat([zero_clas_classifications, classifications], dim=1)



