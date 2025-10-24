import argparse
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

def main():
    parser = argparse.ArgumentParser(description='Fashion MNIST Classifier')
    parser.add_argument('--mode', choices=['train', 'predict', 'visualize'], 
                       required=True, help='Mode to run')
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        from main.train import main as train_main
        train_main()
    elif args.mode == 'predict':
        from main.predict import main as predict_main
        predict_main()
    elif args.mode == 'visualize':
        from main.visualise import main as visualize_main
        visualize_main()

if __name__ == "__main__":
    main()