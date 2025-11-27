"""SQLite tool for database access and schema introspection."""
import sqlite3
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path


class SQLiteTool:
    """Tool for executing SQL queries and introspecting schema."""
    
    def __init__(self, db_path: str):
        """Initialize with database path."""
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found: {db_path}")
        
        # Create lowercase compatibility views
        self._create_views()
    
    def _create_views(self):
        """Create lowercase compatibility views."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        try:
            cursor.execute("CREATE VIEW IF NOT EXISTS orders AS SELECT * FROM Orders;")
            cursor.execute('CREATE VIEW IF NOT EXISTS order_items AS SELECT * FROM "Order Details";')
            cursor.execute("CREATE VIEW IF NOT EXISTS products AS SELECT * FROM Products;")
            cursor.execute("CREATE VIEW IF NOT EXISTS customers AS SELECT * FROM Customers;")
            conn.commit()
        finally:
            conn.close()
    
    def get_schema(self) -> str:
        """Get database schema information."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        schema_info = []
        
        try:
            # Get all tables
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;")
            tables = cursor.fetchall()
            
            for (table_name,) in tables:
                if table_name == 'sqlite_sequence':
                    continue
                
                # Get table schema
                cursor.execute(f"PRAGMA table_info({table_name});")
                columns = cursor.fetchall()
                
                col_info = []
                for col in columns:
                    col_name = col[1]
                    col_type = col[2]
                    col_info.append(f"{col_name} {col_type}")
                
                schema_info.append(f"Table: {table_name}\nColumns: {', '.join(col_info)}")
            
            # Get views
            cursor.execute("SELECT name FROM sqlite_master WHERE type='view' ORDER BY name;")
            views = cursor.fetchall()
            
            for (view_name,) in views:
                cursor.execute(f"PRAGMA table_info({view_name});")
                columns = cursor.fetchall()
                
                col_info = []
                for col in columns:
                    col_name = col[1]
                    col_type = col[2]
                    col_info.append(f"{col_name} {col_type}")
                
                schema_info.append(f"View: {view_name}\nColumns: {', '.join(col_info)}")
        
        finally:
            conn.close()
        
        return "\n\n".join(schema_info)
    
    def execute_query(self, query: str) -> Tuple[Optional[List[Dict[str, Any]]], Optional[str], List[str]]:
        """
        Execute SQL query and return results.
        
        Returns:
            (rows, error_message, column_names)
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row  # Enable column access by name
        cursor = conn.cursor()
        
        try:
            cursor.execute(query)
            
            if query.strip().upper().startswith('SELECT'):
                rows = cursor.fetchall()
                column_names = [description[0] for description in cursor.description]
                result = [dict(row) for row in rows]
                return result, None, column_names
            else:
                conn.commit()
                return None, None, []
        
        except sqlite3.Error as e:
            error_msg = str(e)
            return None, error_msg, []
        
        finally:
            conn.close()
    
    def get_table_names(self) -> List[str]:
        """Get list of all table names."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;")
            tables = [row[0] for row in cursor.fetchall() if row[0] != 'sqlite_sequence']
            
            # Also include views
            cursor.execute("SELECT name FROM sqlite_master WHERE type='view' ORDER BY name;")
            views = [row[0] for row in cursor.fetchall()]
            
            return tables + views
        finally:
            conn.close()

