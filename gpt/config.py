import json

class Config:
    def __init__(self):
        try:
            with open("config.json", "r", encoding="utf-8") as f:
                self.config = json.load(f)

        except FileNotFoundError:
            print("config.json doesn't exist!")

        except json.JSONDecodeError:
            print("config.json syntax error")

        except Exception as e:
            print(f"Reading failed：{e}")
