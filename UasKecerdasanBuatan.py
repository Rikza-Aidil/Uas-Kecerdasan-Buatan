import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# --- 1. Menentukan Variabel Linguistik (Fuzzifikasi) ---

# Input: Suhu (0 sampai 40 derajat Celcius)
suhu = ctrl.Antecedent(np.arange(0, 41, 1), 'suhu')
# Input: Kelembaban (0 sampai 100 persen)
kelembaban = ctrl.Antecedent(np.arange(0, 101, 1), 'kelembaban')
# Output: Kecepatan Kipas (0 sampai 100 persen)
kipas = ctrl.Consequent(np.arange(0, 101, 1), 'kipas')

# Membuat Fungsi Keanggotaan (Membership Functions)
# Suhu: Dingin, Hangat, Panas
suhu['dingin'] = fuzz.trimf(suhu.universe, [0, 0, 20])
suhu['hangat'] = fuzz.trimf(suhu.universe, [15, 25, 35])
suhu['panas'] = fuzz.trimf(suhu.universe, [30, 40, 40])

# Kelembaban: Kering, Lembab
kelembaban['kering'] = fuzz.trapmf(kelembaban.universe, [0, 0, 30, 60])
kelembaban['lembab'] = fuzz.trapmf(kelembaban.universe, [40, 70, 100, 100])

# Kecepatan Kipas: Lambat, Sedang, Cepat
kipas['lambat'] = fuzz.trimf(kipas.universe, [0, 0, 50])
kipas['sedang'] = fuzz.trimf(kipas.universe, [20, 50, 80])
kipas['cepat'] = fuzz.trimf(kipas.universe, [50, 100, 100])

# --- 2. Basis Aturan (Rule Base) ---
# Logika Mamdani: IF (Input) THEN (Output)

rule1 = ctrl.Rule(suhu['dingin'] & kelembaban['kering'], kipas['lambat'])
rule2 = ctrl.Rule(suhu['dingin'] & kelembaban['lembab'], kipas['lambat'])
rule3 = ctrl.Rule(suhu['hangat'] & kelembaban['kering'], kipas['sedang'])
rule4 = ctrl.Rule(suhu['hangat'] & kelembaban['lembab'], kipas['cepat']) # Lembab membuat terasa lebih panas
rule5 = ctrl.Rule(suhu['panas'], kipas['cepat'])

# --- 3. Sistem Inferensi ---

kipas_ctrl = ctrl.ControlSystem([rule1, rule2, rule3, rule4, rule5])
simulasi_kipas = ctrl.ControlSystemSimulation(kipas_ctrl)

# --- 4. Pengujian (Defuzzifikasi) ---

# Kasus Uji: Suhu 32 Derajat (Panas) dan Kelembaban 45% (Agak Kering)
input_suhu = 32
input_lembab = 45

print(f"Input -> Suhu: {input_suhu}°C, Kelembaban: {input_lembab}%")

simulasi_kipas.input['suhu'] = input_suhu
simulasi_kipas.input['kelembaban'] = input_lembab

# Hitung hasil
simulasi_kipas.compute()

# Output
kecepatan_akhir = simulasi_kipas.output['kipas']
print(f"Output -> Kecepatan Kipas yang disarankan: {kecepatan_akhir:.2f}%")

# Visualisasi (Opsional, akan muncul window grafik jika dijalankan di lokal)
# suhu.view()
# kipas.view(sim=simulasi_kipas)