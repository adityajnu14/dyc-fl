import uvicorn
from fastapi import FastAPI
import flwr as fl
import threading
import time

app = FastAPI()

# --- 1. CONFIGURATION ---
# Manually define the "Active Outbreak"
CURRENT_TASK = {
    "task_id": "dengue_outbreak_v1",
    "required_file": "dengue.csv",
    "status": "active"
}

# Track who has joined the cluster
registered_nodes = []

# --- 2. CONTEXT MANAGER API ---

@app.get("/")
def home():
    return {"message": "DyC-FL Cloud Server is Running"}

@app.get("/get_task")
def get_task():
    """Fog nodes call this to check if there is a job available."""
    return CURRENT_TASK

@app.post("/register_node")
def register_node(node_id: str):
    """Nodes call this to 'Opt-In' to the cluster."""
    if node_id not in registered_nodes:
        registered_nodes.append(node_id)
        print(f"[Context Manager] Node '{node_id}' joined the cluster.")
    return {"status": "registered", "cluster_size": len(registered_nodes)}

# --- 3. FEDERATED LEARNING SERVER ---

def start_fl_server():
    """Starting the Flower server in a background thread."""
    print("[FL Server] Waiting for nodes to connect...")
    
    # Strategy: Wait for at least 2 clients to be available before training
    strategy = fl.server.strategy.FedAvg(
        min_fit_clients=2,        # Minimum clients to train
        min_available_clients=2,  # Minimum clients connected to start
        min_evaluate_clients=2,
    )
    
    # Start the server (this blocks, so we run it in a thread)
    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=5),
        strategy=strategy
    )

if __name__ == "__main__":
    # Start FL Server in background
    fl_thread = threading.Thread(target=start_fl_server, daemon=True)
    fl_thread.start()

    # Start API Server (Blocking)
    print("[API] Starting Control Plane on Port 8000...")
    uvicorn.run(app, host="0.0.0.0", port=8000)