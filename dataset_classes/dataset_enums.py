from enum import Enum

class SampleContext(Enum):
    STANDARD = 0
    MOVEMENT_START = 1
    BLOCK_START = 2
    FILLER = -1
    

class LabelType(Enum): 
    SingleClassLabels = 0
    MultiCoordinate = 1