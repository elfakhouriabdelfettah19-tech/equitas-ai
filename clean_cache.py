import shutil

# Chemins des dossiers à supprimer
hub_path = r"C:\Users\Hp\.cache\huggingface\hub\models--microsoft--Phi-3-mini-4k-instruct"
modules_path = r"C:\Users\Hp\.cache\huggingface\modules\transformers_modules\microsoft\Phi_hyphen_3_hyphen_mini_hyphen_4k_hyphen_instruct"

# Suppression
shutil.rmtree(hub_path, ignore_errors=True)
shutil.rmtree(modules_path, ignore_errors=True)

print("✅ Cache nettoyé.")