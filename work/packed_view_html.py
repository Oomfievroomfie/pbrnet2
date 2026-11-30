from pathlib import Path

p = Path("web/template.html")
s = p.read_text(encoding="utf-8")

# 1. add a packed view next to the channel views
old = """  <section class="views">
    <div class="view"><canvas id="c_albedo"></canvas><div class="cap"><span>albedo</span><span id="i_albedo"></span></div></div>
    <div class="view"><canvas id="c_rough"></canvas><div class="cap"><span>Roughness</span><span id="i_rough"></span></div></div>
    <div class="view"><canvas id="c_ao"></canvas><div class="cap"><span>Ambient Occlusion</span><span id="i_ao"></span></div></div>
    <div class="view"><canvas id="c_metal"></canvas><div class="cap"><span>Metalness</span><span id="i_metal"></span></div></div>
  </section>"""
assert s.count(old) == 1
new = """  <section class="views" id="views">
    <div class="view" id="v_albedo"><canvas id="c_albedo"></canvas><div class="cap"><span>albedo</span><span id="i_albedo"></span></div></div>
    <div class="view ch" id="v_rough"><canvas id="c_rough"></canvas><div class="cap"><span>Roughness</span><span id="i_rough"></span></div></div>
    <div class="view ch" id="v_ao"><canvas id="c_ao"></canvas><div class="cap"><span>Ambient Occlusion</span><span id="i_ao"></span></div></div>
    <div class="view ch" id="v_metal"><canvas id="c_metal"></canvas><div class="cap"><span>Metalness</span><span id="i_metal"></span></div></div>
    <div class="view packed" id="v_packed"><canvas id="c_packed"></canvas><div class="cap"><span id="l_packed">packed</span><span id="i_packed"></span></div></div>
  </section>"""
s = s.replace(old, new)

# 2. CSS for the two display modes
old = """  .cap {
    flex: 0 0 auto; font-size: 12px; color: var(--dim); padding: 6px 2px 0;
    display: flex; justify-content: space-between; gap: 8px;
  }"""
assert s.count(old) == 1
new = """  .cap {
    flex: 0 0 auto; font-size: 12px; color: var(--dim); padding: 6px 2px 0;
    display: flex; justify-content: space-between; gap: 8px;
  }
  /* separate maps by default; the packed texture replaces the three channel views */
  #v_packed { display: none; }
  section.views.packed .ch { display: none; }
  section.views.packed #v_packed { display: flex; }"""
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("views markup and CSS updated")
