import os
import time
import requests
import flwr as fl
# Import Torch safely to check for crashes immediately
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    print(f"✅ PyTorch {torch.__version__} loaded successfully on {os.uname().machine}")
except ImportError as e:
    print(f"❌ CRITICAL: PyTorch failed to import: {e}")
    exit(1)

import pandas as pd
import numpy as np

# --- CONFIG ---
NODE_ID = os.getenv("NODE_ID", "Unknown_Node")
SERVER_URL = os.getenv("SERVER_URL", "http://localhost:8000")
FL_SERVER = os.getenv("FL_SERVER", "localhost:8080")
DATA_DIR = "/app/data"

# --- MODEL ---
class SimpleNet(nn.Module):
    def __init__(self, input_shape):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(input_shape, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.sigmoid(self.fc2(x))
        return x

# --- FLOWER CLIENT ---
class DiseaseClient(fl.client.NumPyClient):
    def __init__(self, net, train_loader, valloader):
        self.net = net
        self.train_loader = train_loader
        self.valloader = valloader

    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in self.net.state_dict().items()]

    def set_parameters(self, parameters):
        params_dict = zip(self.net.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        self.net.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        try:
            self.set_parameters(parameters)
            criterion = nn.BCELoss()
            optimizer = optim.SGD(self.net.parameters(), lr=0.01, momentum=0.9)
            
            self.net.train()
            for images, labels in self.train_loader:
                optimizer.zero_grad()
                outputs = self.net(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
            return self.get_parameters(config={}), len(self.train_loader.dataset), {}
        except Exception as e:
            print(f"❌ TRAINING ERROR on {NODE_ID}: {e}")
            raise e

    def evaluate(self, parameters, config):
        try:
            self.set_parameters(parameters)
            criterion = nn.BCELoss()
            loss = 0.0
            self.net.eval()
            with torch.no_grad():
                for images, labels in self.valloader:
                    outputs = self.net(images)
                    loss += criterion(outputs, labels).item()
            return float(loss), len(self.valloader.dataset), {"loss": float(loss)}
        except Exception as e:
            print(f"❌ EVALUATION ERROR on {NODE_ID}: {e}")
            raise e

# --- DATA LOADER ---
def load_data(csv_path):
    try:
        df = pd.read_csv(csv_path)
        X = df.iloc[:, :-1].values.astype(np.float32)
        y = df.iloc[:, -1].values.astype(np.float32).reshape(-1, 1)
        dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        return DataLoader(dataset, batch_size=2, shuffle=True)
    except Exception as e:
        print(f"❌ Data Load Error: {e}")
        return None

# --- MAIN ---
def main():
    print(f"🏥 Fog Node [{NODE_ID}] Online.")
    while True:
        try:
            resp = requests.get(f"{SERVER_URL}/get_task", timeout=5)
            if resp.status_code == 200:
                task = resp.json()
                file_path = os.path.join(DATA_DIR, task.get("required_file"))

                if os.path.exists(file_path):
                    print(f"⚡ Found data for {task['task_id']}")
                    requests.post(f"{SERVER_URL}/register_node", params={"node_id": NODE_ID})
                    
                    train_loader = load_data(file_path)
                    if train_loader:
                        input_shape = train_loader.dataset.tensors[0].shape[1]
                        net = SimpleNet(input_shape=input_shape)
                        print("🚀 Connecting to FL Server...")
                        fl.client.start_numpy_client(
                            server_address=FL_SERVER,
                            client=DiseaseClient(net, train_loader, train_loader)
                        )
                        print("✅ Round Complete. Sleeping...")
                        time.sleep(15)
                else:
                    print(f"💤 No data. Sleeping...")
        except Exception as e:
            print(f"⚠️ Connection Error: {e}")
        time.sleep(10)

if __name__ == "__main__":
    main()