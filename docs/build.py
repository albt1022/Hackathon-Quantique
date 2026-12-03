"""Build index.html (the published single-file page) from page.html + model.js."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
page = open(os.path.join(HERE, "page.html")).read()
model = open(os.path.join(HERE, "model.js")).read().split("if(typeof module")[0]
open(os.path.join(HERE, "index.html"), "w").write(page.replace("/*MODEL*/", model))
print("wrote index.html")
