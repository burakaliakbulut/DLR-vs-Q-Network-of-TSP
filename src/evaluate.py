import time
import numpy as np
import matplotlib.pyplot as plt
import os
from typing import List
from environment import TSPEnv
from greedy import GreedyTSP
from train import train_agent

def plot_paths(coords: np.ndarray, greedy_path: List[int], greedy_dist: float, drl_path: List[int], drl_dist: float) -> None:
    """Her iki algoritmanın bulduğu rotaları yan yana çizer ve kaydeder."""
    # plt.subplots için tip denetimini yoksayıyoruz
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6)) # type: ignore
    
    ax1.scatter(coords[:, 0], coords[:, 1], c='red', s=100, zorder=5)
    for i in range(len(greedy_path) - 1):
        start = coords[greedy_path[i]]
        end = coords[greedy_path[i+1]]
        ax1.plot([start[0], end[0]], [start[1], end[1]], c='blue', linewidth=2, alpha=0.7)
    
    ax1.set_title(f"Açgözlü (Greedy) Yöntem\nToplam Mesafe: {greedy_dist:.4f}")
    ax1.grid(True, linestyle='--', alpha=0.6)
    
    ax2.scatter(coords[:, 0], coords[:, 1], c='red', s=100, zorder=5)
    for i in range(len(drl_path) - 1):
        start = coords[drl_path[i]]
        end = coords[drl_path[i+1]]
        ax2.plot([start[0], end[0]], [start[1], end[1]], c='green', linewidth=2, alpha=0.7)
        
    ax2.set_title(f"Deep Q-Network (DRL)\nToplam Mesafe: {drl_dist:.4f}")
    ax2.grid(True, linestyle='--', alpha=0.6)
    
    # fig değişkenini kullandık ve type: ignore ekledik
    fig.suptitle("Gezgin Satıcı Problemi (TSP) - Rota Karşılaştırması", fontsize=16) # type: ignore
    
    os.makedirs('../results', exist_ok=True)
    # plt yerine doğrudan fig üzerinden kaydettik
    fig.savefig('../results/tsp_comparison.png', dpi=300, bbox_inches='tight') # type: ignore
    print("Karşılaştırma grafiği '../results/tsp_comparison.png' olarak kaydedildi.")
    plt.show() # type: ignore

def evaluate() -> None:
    print("Önce model eğitiliyor (Bu işlem train.py üzerinden otomatik başlar)...")
    trained_agent, _ = train_agent()
    
    print("\n--- TEST AŞAMASI BAŞLIYOR ---")
    num_test_cities: int = 10
    test_env = TSPEnv(num_cities=num_test_cities)
    test_coords: np.ndarray = test_env.city_coords
    
    print("Greedy algoritması çalıştırılıyor...")
    start_time: float = time.time()
    greedy_solver = GreedyTSP(test_coords)
    greedy_path, greedy_dist = greedy_solver.solve(start_city=0)
    greedy_time: float = time.time() - start_time
    
    print("Eğitilmiş DRL modeli çalıştırılıyor...")
    start_time = time.time()
    state = test_env.reset()
    drl_path: List[int] = [0]
    drl_dist: float = 0.0
    done: bool = False
    
    trained_agent.epsilon = 0.0 
    
    while not done:
        action: int = trained_agent.act(state)
        next_state, reward, done = test_env.step(action)
        
        drl_path.append(action)
        drl_dist += abs(reward) 
        state = next_state
        
    drl_time: float = time.time() - start_time
    
    print("\n--- DENEYSEL SONUÇLAR ---")
    print(f"Şehir Sayısı: {num_test_cities}")
    print("-" * 30)
    print("Açgözlü (Greedy) Yöntem:")
    print(f"Çalışma Süresi: {greedy_time:.5f} saniye")
    print(f"Bulunan Mesafe: {greedy_dist:.4f}")
    print("-" * 30)
    print("DRL (Yapay Zeka) Yöntemi:")
    print(f"Çalışma Süresi: {drl_time:.5f} saniye")
    print(f"Bulunan Mesafe: {drl_dist:.4f}")
    
    plot_paths(test_coords, greedy_path, greedy_dist, drl_path, drl_dist)

if __name__ == "__main__":
    evaluate()