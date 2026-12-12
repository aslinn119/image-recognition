from streamlit.testing.v1 import AppTest
from pathlib import Path
import cv2,numpy as np
from unittest.mock import patch
from image_retrieval import robust
im=cv2.imencode(".png",np.full((500,500,3),130,np.uint8))[1].tobytes()
for name in ["formal","adaptive"]:
 a=AppTest.from_file(str(Path("scripts/"+name+"_app.py").resolve()),default_timeout=45).run()
 def click(label):
  next(b for b in a.button if b.label==label).click().run()
  assert not a.exception
 click("加载索引")
 a.get("file_uploader")[0].upload("blank.png",im,"image/png").run()
 for state in [False,True,False]:
  next(c for c in a.checkbox if c.label=="增强检索").set_value(state).run()
  with patch.object(robust,"_search_with_features",wraps=robust._search_with_features) as spy:
   click("开始检索")
   print(name,state,spy.call_count,a.session_state["last_search"]["retry"],flush=True)
   assert spy.call_count==int(state)
