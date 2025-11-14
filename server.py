from flask import Flask, request, jsonify
import torch
import torch.nn as nn

app = Flask(__name__)

# ---------- Model ----------
class SimpleNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(784, 10)

    def forward(self, x):
        return self.fc(x)

global_model = SimpleNN()
global_weights = global_model.state_dict()

# ---------- Send weights to client ----------
@app.route("/get_weights", methods=["GET"])
def get_weights():
    return jsonify({k: v.tolist() for k, v in global_weights.items()})

# ---------- Receive updated weights ----------
@app.route("/send_update", methods=["POST"])
def receive_update():
    global global_weights, global_model

    client_weights = request.json["weights"]

    # convert lists → tensors
    client_weights = {k: torch.tensor(v) for k, v in client_weights.items()}

    # FedAvg (only 1 client for now)
    for key in global_weights:
        global_weights[key] = (global_weights[key] + client_weights[key]) / 2

    global_model.load_state_dict(global_weights)

    return jsonify({"status": "update received"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
