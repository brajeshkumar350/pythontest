menu =["one","two","three","four","five","three","four","five"]

test = [t for t in menu if len(t) > 3]
print(test)

uniques={t for t in menu}
print(uniques)

test ={"a":1,"b":2,"c":3}

test2={k:v*2 for k,v in test.items()}
print(test2)