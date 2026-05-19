import os
import sys
print("CWD:", os.getcwd())
print("sys.path:", sys.path)
print("agent exists:", os.path.isdir(os.path.join(os.getcwd(), 'agent')))

# Try to find agent module
for p in sys.path:
    if p == '':
        p = os.getcwd()
    candidate = os.path.join(p, 'agent')
    if os.path.isdir(candidate):
        print("Found agent at:", candidate)
        print("Contents:", os.listdir(candidate))
        break
else:
    print("agent not found in sys.path")

# Now try import
try:
    from agent.reward import Grid_V2G_profitmaxV2
    print("Import SUCCESS")
except Exception as e:
    print("Import FAIL:", e)
