with open('app.py', 'rb') as f:
    content = f.read()
idx = content.find(b'    return [m.slug for m in models]')
print(repr(content[idx:idx+60]))