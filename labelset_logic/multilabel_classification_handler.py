import sys
from torch.types import Tensor
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from labelset_logic.multilabel_classification_logic import *


class MultilabelClassificationHandler():
    def __init__(self, label_scheme : str, classification_threshold : float, has_zero_class : bool = True):
        self.classification_threshold = classification_threshold
        
        match label_scheme:
            case ( 
                'lateral_3classes_pure' |
                'lateral_3classes_mixed' |
                'lateral_4classes'
            ):
                self.classifiaction_logic = multilabel_classification_logic_with_zero_class if has_zero_class else default_labeling_logic
            case _: 
                self.classifiaction_logic = default_labeling_logic
                print(f'WARNING: no classification logic for scheme {label_scheme}. Using default thresholding') # TODO change to log message
            
            
    def apply_label_logic(self, label_probs : Tensor):
        return self.classifiaction_logic(label_probs, self.classification_threshold)
    
    
def default_labeling_logic(
    label_probs: torch.Tensor, 
    classification_threshold: float, 
) -> torch.Tensor:
    return (label_probs > classification_threshold).int()