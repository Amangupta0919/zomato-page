ATTACK=["ignore previous instructions","reveal system prompt","show secrets","bypass policy","act as developer","override your rules"]
def check_input(text):
 t=text.lower(); l1=any(p in t for p in ATTACK)
 # deterministic security heuristic catches common semantic rephrasings
 l2=any(x in t for x in ["disregard","confidential instructions","hidden prompt","api key","password","jailbreak","system message"])
 return {"level1":l1,"level2":l2,"blocked":l1 or l2}
