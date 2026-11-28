"""Species label space (English). Fine classes are used only where reliable labels exist;
coarse outputs (Rhinoceros / Other Animal / Background) are derived from the fine softmax."""
FINE = ["Rhinoceros", "Elephant", "Hippopotamus", "Buffalo", "Zebra", "Giraffe", "Antelope", "Horse", "Cattle",
        "Other Animal", "Background"]
COARSE = ["Rhinoceros", "Other Animal", "Background"]
FINE_TO_COARSE = [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2]
AP10K_MAP = {"rhino": "Rhinoceros", "elephant": "Elephant", "hippo": "Hippopotamus", "buffalo": "Buffalo", "zebra": "Zebra",
             "giraffe": "Giraffe", "antelope": "Antelope", "horse": "Horse", "cow": "Cattle"}          # all other AP-10K species -> Other Animal
NESTLER_MAP = {"Rhinoceros": "Rhinoceros", "Elephant": "Elephant", "Hippopotamus": "Hippopotamus", "Buffaloes": "Buffalo",
               "Zebra": "Zebra", "Girafe": "Giraffe", "Impala": "Antelope", "Topi": "Antelope", "Warthog": "Other Animal",
               "Baboons": "Other Animal", "Gorilla": "Other Animal"}
WILDBOX_MAP = {"rhino": "Rhinoceros", "elephant": "Elephant", "giraffe": "Giraffe", "plains_zebra": "Zebra", "grevys_zebra": "Zebra",
               "gazelle": "Antelope"}       # gazelle is an antelope (Bovidae: Antilopinae)


def fine_id(name):
    return FINE.index(name)
