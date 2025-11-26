import os,shutil
path_list=os.listdir("./")
for path in path_list:
    logs_path=os.path.join("./",path,"logs")
    if os.path.exists(logs_path):
        shutil.rmtree(logs_path)
    models_path=os.path.join("./",path,"models")
    if os.path.exists(models_path):
        models_list=os.listdir(models_path)
        for model in models_list:
            if "final" not in model:
                os.remove(os.path.join(models_path,model))
            print(model)

