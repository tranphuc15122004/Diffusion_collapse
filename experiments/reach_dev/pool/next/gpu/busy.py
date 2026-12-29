import os, time
for k in range(15):
    print(time.strftime('%H:%M:%S'), 'free' if os.path.exists('/content/next/over') else 'at work', flush=True); time.sleep(10)
