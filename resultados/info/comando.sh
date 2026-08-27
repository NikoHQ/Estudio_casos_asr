mkdir -p resultados/info

git -C whisper.cpp rev-parse HEAD > resultados/info/whisper_commit.txt
ollama --version > resultados/info/ollama_version.txt
ollama list > resultados/info/ollama_models.txt
lscpu > resultados/info/cpu.txt
free -h > resultados/info/ram.txt
uname -a > resultados/info/os.txt
