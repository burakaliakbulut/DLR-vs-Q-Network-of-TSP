# Gezgin Satıcı Problemi (TSP) - DQN ve Açgözlü Yaklaşım Karşılaştırması

Bu proje, kombinatoryal optimizasyon alanında NP-Hard sınıfında yer alan Gezgin Satıcı Problemi'nin (Traveling Salesman Problem - TSP) çözümü için klasik bir sezgisel yöntem olan **Açgözlü (Greedy) Algoritma** ile modern bir "Learning to Optimize" yaklaşımı olan **Derin Pekiştirmeli Öğrenme (Deep Q-Network - DQN)** modellerinin performansını karşılaştırmaktadır.

## Proje Mimarisi (Klasör Yapısı)

Proje, yazılım mühendisliği prensiplerine ve modüler yapıya uygun olarak aşağıdaki gibi organize edilmiştir:

* `data/`: Projede harita ve şehir verileri çalışma zamanında (runtime) dinamik olarak üretildiği için statik veri seti kullanılmamıştır.
* `report/`: IEEE formatında hazırlanan akademik proje bildirisi (PDF) ve LaTeX kaynak dosyaları.
* `results/`: Model eğitimi ve test aşamalarında üretilen yakınsama ve rota grafikleri (otomatik kaydedilir).
* `src/`: Projenin kaynak kodları.
    * `agent.py`: DQN modelinin mimarisi ve karar alma mekanizmaları.
    * `environment.py`: TSP'nin Markov Karar Süreci (MDP) olarak modellendiği özel çevre.
    * `greedy.py`: Klasik En Yakın Komşu (Açgözlü) algoritması.
    * `train.py`: DQN modelinin eğitim sürecini başlatan ve loglayan betik.
    * `evaluate.py`: İki algoritmayı test verisi üzerinde yarıştıran ve görselleştiren ana betik.
* `requirements.txt`: Projenin bağımlılıkları.

## Kurulum ve Çalıştırma

Projeyi yerel bilgisayarınızda çalıştırmak için aşağıdaki adımları izleyebilirsiniz.

**1. Gerekli kütüphaneleri kurun:**
Proje dizininde bir terminal açın ve bağımlılıkları yükleyin:
```bash
pip install -r requirements.txt