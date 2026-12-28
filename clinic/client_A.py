import os
import sys
import flwr as fl

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from federated.client import ClinicFlowerClient


def main(server_address: str = "127.0.0.1:8080"):
    csv_path = os.path.join(project_root, "data", "clinic_A.csv")
    client = ClinicFlowerClient(csv_path=csv_path, local_epochs=1, batch_size=64, learning_rate=0.001, random_seed=42)
    fl.client.start_client(server_address=server_address, client=client.to_client())


if __name__ == "__main__":
    main()
