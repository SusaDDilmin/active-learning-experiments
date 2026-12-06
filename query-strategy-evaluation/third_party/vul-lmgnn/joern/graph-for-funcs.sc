/* graph-for-funcs.sc

   REWRITTEN for Joern v2.0.x (tested target: v2.0.329). The original script of the
   Vul-LMGNN authors was written for a much older Joern and does not compile here.
   See ../UPSTREAM.md for what changed and why.

   Run it with a time limit (Joern does not always exit after an error):

     timeout 300 joern --script graph-for-funcs.sc \
         --param cpgFile=/abs/path/to/file.bin --param outFile=/abs/path/to/out.json

   Input:  a CPG file made by joern-parse.
   Output: a JSON file with the same shape the Python code in ../utils/ reads:

   {"functions": [ {"function": <full name>, "id": "Method@<id>", "file": <file name>,
                    "AST": [ node, ... ], "CFG": [], "PDG": []} ]}

   node = {"id": "<Label>@<id>",
           "edges": [ {"id": "Cpg@<KIND>_<outId>_<inId>", "in": <node id>, "out": <node id>} ],
           "properties": [ {"key": <name>, "value": <string>} ]}

   Notes:
   - The Python code reads only "AST". "CFG" and "PDG" are written as empty lists.
   - The edges of each node are its AST and CFG edges. All of them get the type "Cpg"
     (the value of "embed.edge_type" in configs.json), so the GNN sees both kinds.
   - External methods and the fake method "<global>" are skipped.
*/

import scala.jdk.CollectionConverters.*

def esc(s: String): String = {
  val sb = new StringBuilder
  s.foreach {
    case '"'           => sb.append("\\\"")
    case '\\'          => sb.append("\\\\")
    case '\n'          => sb.append("\\n")
    case '\r'          => sb.append("\\r")
    case '\t'          => sb.append("\\t")
    case c if c < ' '  => sb.append("\\u%04x".format(c.toInt))
    case c             => sb.append(c)
  }
  sb.toString
}

def q(s: String): String = "\"" + esc(s) + "\""

// The Python code reads the label from the text before "@" (for example "Call@12").
def nid(n: overflowdb.Node): String = n.getClass.getSimpleName + "@" + n.id()

def nodeJson(node: overflowdb.Node): String = {
  val edgeList = node.inE("AST", "CFG").asScala.toList ++ node.outE("AST", "CFG").asScala.toList
  val edges = edgeList.map { e =>
    "{\"id\":" + q("Cpg@" + e.label + "_" + e.outNode.id + "_" + e.inNode.id) +
      ",\"in\":" + q(nid(e.inNode)) + ",\"out\":" + q(nid(e.outNode)) + "}"
  }
  val props = node.propertiesMap.asScala.toList.map { case (k, v) =>
    // The current Joern writes "<empty>" or "<unknown>" when a type is not known. The Python
    // code expects "ANY" (it then does not put the type in front of the node code).
    val raw = String.valueOf(v)
    val value = if (k == "TYPE_FULL_NAME" && (raw == "<empty>" || raw == "<unknown>")) "ANY" else raw
    "{\"key\":" + q(k) + ",\"value\":" + q(value) + "}"
  }
  "{\"id\":" + q(nid(node)) + ",\"edges\":[" + edges.mkString(",") + "],\"properties\":[" +
    props.mkString(",") + "]}"
}

@main def exec(cpgFile: String, outFile: String): Unit = {
  importCpg(cpgFile)

  val functions = cpg.method.isExternal(false).filterNot(_.name == "<global>").l.map { m =>
    val astNodes = m.ast.l.filter(_.id != m.id).map(n => nodeJson(n))
    "{\"function\":" + q(m.fullName) + ",\"id\":" + q(nid(m)) + ",\"file\":" + q(m.filename) +
      ",\"AST\":[" + astNodes.mkString(",") + "],\"CFG\":[],\"PDG\":[]}"
  }

  val json = "{\"functions\":[" + functions.mkString(",") + "]}"
  java.nio.file.Files.writeString(java.nio.file.Paths.get(outFile), json)
  println("graph-for-funcs: wrote " + functions.size + " functions to " + outFile)
}
