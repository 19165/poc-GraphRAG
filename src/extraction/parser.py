import os
import re
import yaml
from pathlib import Path
from typing import List, Dict, Any, Tuple
from markdown_it import MarkdownIt

def parse_markdown_to_sections(
    file_path: Path, 
    excluded_sections: set = None
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Parses a markdown file using markdown-it-py AST to extract:
    1. YAML frontmatter metadata.
    2. Logical sections based on header hierarchy.
    3. Infobox markdown tables converted to natural language sentences.
    
    Returns:
        tuple: (frontmatter_dict, list_of_sections)
        Where list_of_sections has elements like:
        {
            "header_path": {"Header_1": "Amana Osaki", "Header_2": "Biographies"},
            "text": "..."
        }
    """
    if excluded_sections is None:
        excluded_sections = set()
        
    content = file_path.read_text(encoding="utf-8")
    
    # 1. Parse YAML frontmatter
    frontmatter_match = re.match(r"^---\s*\n(.*?)\n---\s*\n", content, re.DOTALL)
    frontmatter = {}
    body_content = content
    
    if frontmatter_match:
        yaml_content = frontmatter_match.group(1)
        try:
            frontmatter = yaml.safe_load(yaml_content) or {}
        except Exception as e:
            print(f"Error parsing YAML in {file_path.name}: {e}")
        body_content = content[frontmatter_match.end():]
        
    # 2. Parse using markdown-it-py AST
    md = MarkdownIt().enable("table")
    tokens = md.parse(body_content)
    
    sections = []
    current_headers = {"Header_1": "", "Header_2": "", "Header_3": ""}
    current_text_blocks = []
    
    def get_headers_copy():
        return {k: v for k, v in current_headers.items() if v}
        
    def save_current_section():
        nonlocal current_text_blocks
        if current_text_blocks:
            # Check if any level of active headers matches the exclusion set or represents noise templates
            is_excluded = False
            for h_val in current_headers.values():
                if h_val:
                    # Clean markdown links from header text before matching
                    clean_h = re.sub(r"\[([^\]]*)\]\((?:[^()]+|\([^()]*\))*\)", r"\1", h_val).strip()
                    
                    # 1. Direct match with user-provided excluded sections
                    if clean_h in excluded_sections:
                        is_excluded = True
                        break
                        
                    # 2. Check for collapsible components (e.g. collapseTable, [show] or [hide])
                    if "collapseTable" in h_val or "javascript:" in h_val:
                        is_excluded = True
                        break
                    if clean_h.startswith("show") or clean_h.startswith("hide"):
                        is_excluded = True
                        break
                        
                    # 3. Check for navigation list templates (contains | separators)
                    if "|" in h_val:
                        is_excluded = True
                        break
                        
                    # 4. Check for pure image headers
                    if "File:" in h_val or ".png" in h_val or ".jpg" in h_val:
                        is_excluded = True
                        break
                        
                    # 5. Check for boilerplate navigation menu
                    if "Navigation menu" in clean_h:
                        is_excluded = True
                        break
            
            if not is_excluded:
                merged_text = "\n".join(current_text_blocks).strip()
                if merged_text:
                    sections.append({
                        "header_path": get_headers_copy(),
                        "text": merged_text
                    })
            current_text_blocks = []

    idx = 0
    while idx < len(tokens):
        token = tokens[idx]
        
        # A. HEADING OPEN HANDLING
        if token.type == "heading_open":
            # Save the text accumulated in the previous section
            save_current_section()
            
            # Determine level
            level = int(token.tag[1]) # e.g. "h2" -> 2
            
            # Next token contains the inline heading text
            title_text = ""
            if idx + 1 < len(tokens) and tokens[idx + 1].type == "inline":
                title_text = tokens[idx + 1].content.strip()
                idx += 1 # Skip inline token
                
            # Update header state
            if level == 1:
                current_headers["Header_1"] = title_text
                current_headers["Header_2"] = ""
                current_headers["Header_3"] = ""
            elif level == 2:
                current_headers["Header_2"] = title_text
                current_headers["Header_3"] = ""
            elif level == 3:
                current_headers["Header_3"] = title_text
                
        # B. TABLE HANDLING
        elif token.type == "table_open":
            table_rows = []
            current_row = []
            cell_content = ""
            
            idx += 1
            while idx < len(tokens) and tokens[idx].type != "table_close":
                t = tokens[idx]
                if t.type in ("td_open", "th_open"):
                    cell_content = ""
                elif t.type == "inline":
                    cell_content += t.content
                elif t.type in ("td_close", "th_close"):
                    current_row.append(cell_content.strip())
                elif t.type == "tr_close":
                    if current_row:
                        table_rows.append(current_row)
                    current_row = []
                idx += 1
                
            # Deduce target character name from Header_1 or file name
            char_name = current_headers.get("Header_1", "").strip()
            if not char_name:
                # Fallback: parse from file name (e.g. project-imas_wiki_Amana_Osaki.md -> Amana Osaki)
                char_name = file_path.stem.replace("project-imas_wiki_", "").replace("_", " ")
            else:
                # Clean links from character name if any
                char_name = re.sub(r"\[([^\]]*)\]\((?:[^()]+|\([^()]*\))*\)", r"\1", char_name).strip()
                
            sentences = []
            for row in table_rows:
                if len(row) == 2:
                    key, val = row[0], row[1]
                    # Clean formatting
                    key = key.replace("_", "").strip().rstrip(":").strip()
                    # Clean value links and brackets
                    val = re.sub(r"\[([^\]]*)\]\((?:[^()]+|\([^()]*\))*\)", r"\1", val)
                    val = re.sub(r"\s*\([^)]*\)", "", val)
                    val = val.strip("|").strip()
                    
                    if val and val != "":
                        sentences.append(f"{key} of {char_name} is {val}.")
                        
            if sentences:
                current_text_blocks.append(" ".join(sentences))
                
        # C. PARAGRAPH OR LIST ITEM INLINE CONTENT
        elif token.type == "inline":
            text = token.content.strip()
            # Clean markdown link formatting: [Name](/Link) -> Name
            text_clean = re.sub(r"\[([^\]]*)\]\((?:[^()]+|\([^()]*\))*\)", r"\1", text)
            if text_clean:
                current_text_blocks.append(text_clean)
                
        idx += 1
        
    # Save the final block
    save_current_section()
    
    return frontmatter, sections
