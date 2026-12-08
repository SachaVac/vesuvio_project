import kagglehub

# Download latest version
path = kagglehub.competition_download('vesuvius-challenge-ink-detection')

print("Path to competition files:", path)
