# This is a sample Python script.

# Press Shift+F10 to execute it or replace it with your code.
# Press Double Shift to search everywhere for classes, files, tool windows, actions, and settings.


def print_hi(name):
    # Use a breakpoint in the code line below to debug your script.
    from pathlib import Path

    DATA_ROOT = Path("/workspace/datasets")

    african_data = DATA_ROOT / "african-wildlife"
    ap10k_data = DATA_ROOT / "ap10k"
    rhino_data = DATA_ROOT / "rhino_detection"

# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    print_hi('PyCharm')

# See PyCharm help at https://www.jetbrains.com/help/pycharm/
