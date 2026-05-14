import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
from typing import Dict, List, Tuple, Any

# 1. Sinir Ağı Mimarisi (Q-Network)
class DQN(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super(DQN, self).__init__()
        # 3 katmanlı basit bir ileri beslemeli sinir ağı
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

# 2. DRL Ajanı (Satıcımız)
class DQNAgent:
    def __init__(self, num_cities: int):
        self.num_cities = num_cities
        
        # Girdi boyutu: Mevcut şehrin koordinatları (2) + Gidilmiş şehirlerin maskesi (num_cities)
        self.input_dim: int = 2 + num_cities 
        self.output_dim: int = num_cities # Çıktı: Hangi şehre gidileceğinin Q-değerleri
        
        self.policy_net = DQN(self.input_dim, self.output_dim)
        self.target_net = DQN(self.input_dim, self.output_dim)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=0.001)
        
        # Pylance'ı susturan en önemli yer: Memory'nin içindeki verilerin tiplerini açıkça belirttik.
        self.memory: deque[Tuple[Dict[str, Any], int, float, Dict[str, Any], bool]] = deque(maxlen=10000)
        
        # Q-Learning Hiperparametreleri
        self.gamma: float = 0.99       
        self.epsilon: float = 1.0      
        self.epsilon_min: float = 0.05
        self.epsilon_decay: float = 0.995
        self.batch_size: int = 64

    def _get_state_tensor(self, state: Dict[str, Any]) -> torch.Tensor:
        """Environment'tan gelen state sözlüğünü PyTorch tensörüne çevirir."""
        current_city_idx: int = state["current_city"]
        coords: np.ndarray = state["coordinates"][current_city_idx]
        
        # Gidilmiş şehirleri 1, gidilmemişleri 0 yapan bir maske
        visited_mask = np.zeros(self.num_cities)
        visited_mask[state["visited_cities"]] = 1.0
        
        # Koordinat ve maskeyi birleştir
        state_vec = np.concatenate([coords, visited_mask])
        return torch.FloatTensor(state_vec).unsqueeze(0)

    def act(self, state: Dict[str, Any]) -> int:
        """Ajanın aksiyon seçmesi (Epsilon-Greedy Politikası)"""
        visited: List[int] = state["visited_cities"]
        
        if random.random() <= self.epsilon:
            # Rastgele Keşif (Exploration)
            unvisited = [i for i in range(self.num_cities) if i not in visited]
            if not unvisited:
                return 0 # Hata önleyici
            return random.choice(unvisited)
        
        # Bilgiyi Kullan (Exploitation)
        state_tensor = self._get_state_tensor(state)
        with torch.no_grad():
            q_values = self.policy_net(state_tensor).squeeze()
            
            for city in visited:
                q_values[city] = -float('inf')
                
            return int(q_values.argmax().item())

    def remember(self, state: Dict[str, Any], action: int, reward: float, next_state: Dict[str, Any], done: bool) -> None:
        """Deneyimleri belleğe kaydet."""
        self.memory.append((state, action, reward, next_state, done))

    def replay(self) -> None:
        """Bellekten rastgele örnekler alarak modeli eğit."""
        if len(self.memory) < self.batch_size:
            return
            
        batch = random.sample(self.memory, self.batch_size)
        
        for state, action, reward, next_state, done in batch:
            state_tensor = self._get_state_tensor(state)
            next_state_tensor = self._get_state_tensor(next_state)
            
            target: float = reward
            if not done:
                target = reward + self.gamma * float(torch.max(self.target_net(next_state_tensor)).item())
                
            current_q = self.policy_net(state_tensor)[0][action]
            
            loss = nn.MSELoss()(current_q, torch.tensor(target, dtype=torch.float32))
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step() # type: ignore
            
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay