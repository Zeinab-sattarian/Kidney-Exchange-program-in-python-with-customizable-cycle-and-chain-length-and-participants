import random
from typing import List, Dict, Set, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict
import itertools
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import networkx as nx
from matplotlib.patches import FancyBboxPatch

@dataclass
class Person:
    """Represents a person in the kidney exchange (either donor or recipient)"""
    id: str
    blood_type: str
    hla_markers: List[str]
    pra: float  # Panel Reactive Antibody percentage (0-100)
    location: Tuple[float, float]  # (latitude, longitude)
    
class KidneyExchange:
    """Main kidney exchange system"""
    
    def __init__(self, max_cycle_length=7, max_chain_length=5):
        self.donors = {}  # donor_id -> Person
        self.recipients = {}  # recipient_id -> Person
        self.pairs = {}  # pair_id -> (donor_id, recipient_id)
        self.altruistic_donors = {}  # altruistic_donor_id -> Person
        self.max_cycle_length = max_cycle_length
        self.max_chain_length = max_chain_length
        
        # Blood type compatibility matrix
        self.blood_compatibility = {
            'O': ['O', 'A', 'B', 'AB'],
            'A': ['A', 'AB'],
            'B': ['B', 'AB'],
            'AB': ['AB']
        }
        
        self.graph = defaultdict(list)  # adjacency list for compatible pairs
        self.scores = {}  # (donor_id, recipient_id) -> score
        
    def add_pair(self, pair_id: str, donor: Person, recipient: Person):
        """Add a donor-recipient pair to the exchange"""
        self.pairs[pair_id] = (donor.id, recipient.id)
        self.donors[donor.id] = donor
        self.recipients[recipient.id] = recipient
        
    def add_altruistic_donor(self, donor: Person):
        """Add an altruistic donor (no paired recipient)"""
        self.altruistic_donors[donor.id] = donor
        self.donors[donor.id] = donor
        
    def is_blood_compatible(self, donor_blood: str, recipient_blood: str) -> bool:
        """Check if donor and recipient blood types are compatible"""
        return recipient_blood in self.blood_compatibility.get(donor_blood, [])
    
    def calculate_distance(self, loc1: Tuple[float, float], loc2: Tuple[float, float]) -> float:
        """Calculate distance between two locations (simplified)"""
        return ((loc1[0] - loc2[0])**2 + (loc1[1] - loc2[1])**2)**0.5
    
    def calculate_hla_match(self, donor_hla: List[str], recipient_hla: List[str]) -> float:
        """Calculate HLA compatibility score (0-1, higher is better)"""
        if not donor_hla or not recipient_hla:
            return 0.5
        
        matches = len(set(donor_hla) & set(recipient_hla))
        total_markers = len(set(donor_hla) | set(recipient_hla))
        return matches / total_markers if total_markers > 0 else 0.5
    
    def calculate_score(self, donor_id: str, recipient_id: str) -> float:
        """Calculate compatibility score between donor and recipient"""
        donor = self.donors[donor_id]
        recipient = self.recipients[recipient_id]
        
        # Check blood type compatibility first
        if not self.is_blood_compatible(donor.blood_type, recipient.blood_type):
            return 0.0
        
        # Calculate component scores
        hla_score = self.calculate_hla_match(donor.hla_markers, recipient.hla_markers)
        
        # PRA penalty (higher PRA = harder to match)
        pra_penalty = 1.0 - (recipient.pra / 100.0)
        
        # Distance penalty (closer is better)
        distance = self.calculate_distance(donor.location, recipient.location)
        distance_score = max(0.1, 1.0 - (distance / 100.0))  # normalize to 0.1-1.0
        
        # Weighted final score
        final_score = (hla_score * 0.5 + pra_penalty * 0.3 + distance_score * 0.2) * 100
        
        return final_score
    
    def build_compatibility_graph(self):
        """Build the compatibility graph with edges for compatible donor-recipient pairs"""
        self.graph.clear()
        self.scores.clear()
        
        print("Building compatibility graph...")
        
        # Get all pairs for cycle detection
        all_pairs = list(self.pairs.keys())
        
        # Build edges between pairs for cycles
        for pair1_id in all_pairs:
            donor1_id, recipient1_id = self.pairs[pair1_id]
            
            for pair2_id in all_pairs:
                if pair1_id == pair2_id:
                    continue
                    
                donor2_id, recipient2_id = self.pairs[pair2_id]
                
                # Check if donor1 can donate to recipient2
                score = self.calculate_score(donor1_id, recipient2_id)
                
                if score > 0:
                    self.graph[pair1_id].append(pair2_id)
                    self.scores[(donor1_id, recipient2_id)] = score
        
        # Build edges from altruistic donors to pairs for chains
        for alt_donor_id in self.altruistic_donors:
            for pair_id in all_pairs:
                _, recipient_id = self.pairs[pair_id]
                
                score = self.calculate_score(alt_donor_id, recipient_id)
                
                if score > 0:
                    self.graph[alt_donor_id].append(pair_id)
                    self.scores[(alt_donor_id, recipient_id)] = score
        
        print(f"Graph built with {len(self.pairs)} pairs and {len(self.altruistic_donors)} altruistic donors")
    
    def visualize_graph(self):
        """Visualize the compatibility graph"""
        try:
            # Create NetworkX graph
            G = nx.DiGraph()
            
            # Add nodes
            for pair_id in self.pairs:
                donor_id, recipient_id = self.pairs[pair_id]
                donor = self.donors[donor_id]
                recipient = self.recipients[recipient_id]
                label = f"{pair_id}\nD:{donor.blood_type} R:{recipient.blood_type}"
                G.add_node(pair_id, label=label, node_type='pair')
            
            for alt_donor_id in self.altruistic_donors:
                donor = self.altruistic_donors[alt_donor_id]
                label = f"{alt_donor_id}\nAlt:{donor.blood_type}"
                G.add_node(alt_donor_id, label=label, node_type='altruistic')
            
            # Add edges
            for source, targets in self.graph.items():
                for target in targets:
                    G.add_edge(source, target)
            
            # Create visualization
            plt.figure(figsize=(12, 8))
            
            # Position nodes
            pos = nx.spring_layout(G, k=3, iterations=50)
            
            # Draw nodes
            pair_nodes = [n for n in G.nodes() if n in self.pairs]
            alt_nodes = [n for n in G.nodes() if n in self.altruistic_donors]
            
            # Draw pair nodes (blue)
            nx.draw_networkx_nodes(G, pos, nodelist=pair_nodes, 
                                 node_color='lightblue', node_size=2000, alpha=0.8)
            
            # Draw altruistic donor nodes (green)
            nx.draw_networkx_nodes(G, pos, nodelist=alt_nodes, 
                                 node_color='lightgreen', node_size=2000, alpha=0.8)
            
            # Draw edges
            nx.draw_networkx_edges(G, pos, edge_color='gray', arrows=True, 
                                 arrowsize=20, arrowstyle='->', alpha=0.6)
            
            # Draw labels
            labels = nx.get_node_attributes(G, 'label')
            nx.draw_networkx_labels(G, pos, labels, font_size=8)
            
            plt.title("Kidney Exchange Compatibility Graph", fontsize=16, fontweight='bold')
            plt.axis('off')
            
            # Add legend
            legend_elements = [
                plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='lightblue', 
                          markersize=10, label='Donor-Recipient Pairs'),
                plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='lightgreen', 
                          markersize=10, label='Altruistic Donors')
            ]
            plt.legend(handles=legend_elements, loc='upper right')
            
            plt.tight_layout()
            plt.show()
            
        except ImportError:
            print("Matplotlib and NetworkX are required for visualization.")
            print("Install with: pip install matplotlib networkx")
        except Exception as e:
            print(f"Error creating visualization: {e}")
    
    def find_cycles(self, target_length=None, filter_pair=None) -> List[List[str]]:
        """Find all cycles in the compatibility graph using DFS"""
        cycles = []
        all_cycles = set()  # To avoid duplicates
        
        def dfs(start_pair, current_pair, path):
            if len(path) > self.max_cycle_length:
                return
            
            # Check if we can return to start to form a cycle
            if len(path) >= 2 and start_pair in self.graph[current_pair]:
                # Found a valid cycle
                cycle = path[:]
                # Normalize cycle representation (start with lexicographically smallest)
                min_idx = cycle.index(min(cycle))
                normalized_cycle = cycle[min_idx:] + cycle[:min_idx]
                cycle_tuple = tuple(normalized_cycle)
                
                if cycle_tuple not in all_cycles:
                    all_cycles.add(cycle_tuple)
                    cycles.append(normalized_cycle)
            
            # Continue exploring
            for neighbor in self.graph[current_pair]:
                # Don't revisit nodes in current path and don't allow self-loops
                if neighbor != current_pair and neighbor not in path:
                    path.append(neighbor)
                    dfs(start_pair, neighbor, path)
                    path.pop()
        
        # Try starting from each pair
        for pair_id in self.pairs:
            dfs(pair_id, pair_id, [pair_id])
        
        # Filter cycles by target length if specified
        if target_length is not None:
            cycles = [cycle for cycle in cycles if len(cycle) == target_length]
        
        # Filter cycles by specific pair if specified
        if filter_pair is not None:
            cycles = [cycle for cycle in cycles if filter_pair in cycle]
        
        return cycles
    
    def find_chains(self, target_length=None, filter_pair=None) -> List[List[str]]:
        """Find all chains starting from altruistic donors"""
        chains = []
        
        def dfs_chain(current_node, path, visited_pairs):
            if len(path) > self.max_chain_length:
                return
            
            if len(path) > 1:  # At least one pair in the chain
                chains.append(path[:])
            
            if current_node in self.pairs:  # Current node is a pair
                visited_pairs.add(current_node)
            
            for neighbor in self.graph[current_node]:
                if neighbor not in visited_pairs:
                    path.append(neighbor)
                    dfs_chain(neighbor, path, visited_pairs)
                    path.pop()
            
            if current_node in self.pairs:
                visited_pairs.discard(current_node)
        
        # Start chains from each altruistic donor
        for alt_donor_id in self.altruistic_donors:
            dfs_chain(alt_donor_id, [alt_donor_id], set())
        
        # Filter chains by target length if specified
        if target_length is not None:
            chains = [chain for chain in chains if len(chain) == target_length]
        
        # Filter chains by specific pair if specified
        if filter_pair is not None:
            chains = [chain for chain in chains if filter_pair in chain]
        
        return chains
    
    def run_exchange(self):
        """Run the kidney exchange algorithm"""
        print("KIDNEY EXCHANGE SYSTEM")
        print("=" * 50)
        
        # Get user preferences
        print("\nEnter your preferences:")
        
        # Ask if user wants to filter by specific pair
        filter_pair = None
        while True:
            pair_input = input("Filter by specific pair (enter pair ID like 'P1', or press Enter for all): ").strip()
            if pair_input == "":
                break
            if pair_input in self.pairs:
                filter_pair = pair_input
                print(f"Filtering results to show only cycles and chains involving {filter_pair}")
                break
            else:
                print(f"Pair '{pair_input}' not found. Available pairs: {', '.join(self.pairs.keys())}")
        
        # Get target cycle length
        target_cycle_length = None
        while True:
            try:
                cycle_input = input(f"Target cycle length (2-{self.max_cycle_length}, or press Enter for all): ").strip()
                if cycle_input == "":
                    break
                target_cycle_length = int(cycle_input)
                if 2 <= target_cycle_length <= self.max_cycle_length:
                    break
                else:
                    print(f"Please enter a number between 2 and {self.max_cycle_length}")
            except ValueError:
                print("Please enter a valid number or press Enter")
        
        # Get target chain length
        target_chain_length = None
        while True:
            try:
                chain_input = input(f"Target chain length (2-{self.max_chain_length}, or press Enter for all): ").strip()
                if chain_input == "":
                    break
                target_chain_length = int(chain_input)
                if 2 <= target_chain_length <= self.max_chain_length:
                    break
                else:
                    print(f"Please enter a number between 2 and {self.max_chain_length}")
            except ValueError:
                print("Please enter a valid number or press Enter")
        
        # Ask if user wants to see visualization
        show_viz = input("Show graph visualization? (y/n): ").strip().lower() == 'y'
        
        print("\n" + "=" * 50)
        
        # Build compatibility graph
        self.build_compatibility_graph()
        
        # Show visualization if requested
        if show_viz:
            self.visualize_graph()
        
        # Find cycles and chains
        cycles = self.find_cycles(target_cycle_length, filter_pair)
        chains = self.find_chains(target_chain_length, filter_pair)
        
        # Display cycles
        print("\nFOUND CYCLES:")
        print("=" * 30)
        
        if cycles:
            # Group cycles by length for better display
            cycles_by_length = {}
            for cycle in cycles:
                length = len(cycle)
                if length not in cycles_by_length:
                    cycles_by_length[length] = []
                cycles_by_length[length].append(cycle)
            
            for length in sorted(cycles_by_length.keys()):
                if len(cycles_by_length) > 1:
                    print(f"--- Length {length} Cycles ---")
                
                for i, cycle in enumerate(cycles_by_length[length], 1):
                    print(f"Cycle {i}: {' -> '.join(cycle)} -> {cycle[0]}")
                    print(f"Length: {len(cycle)}")
                    
                    # Show the actual donations
                    print("Donations:")
                    for j in range(len(cycle)):
                        donor_id, _ = self.pairs[cycle[j]]
                        _, recipient_id = self.pairs[cycle[(j + 1) % len(cycle)]]
                        donor = self.donors[donor_id]
                        recipient = self.recipients[recipient_id]
                        print(f"  {donor_id} ({donor.blood_type}) -> {recipient_id} ({recipient.blood_type})")
                    print()
        else:
            if filter_pair:
                print(f"No cycles found involving {filter_pair}.")
            else:
                print("No cycles found.")
        
        # Display chains
        print("\nFOUND CHAINS:")
        print("=" * 30)
        
        if chains:
            # Group chains by length for better display
            chains_by_length = {}
            for chain in chains:
                length = len(chain)
                if length not in chains_by_length:
                    chains_by_length[length] = []
                chains_by_length[length].append(chain)
            
            for length in sorted(chains_by_length.keys()):
                if len(chains_by_length) > 1:
                    print(f"--- Length {length} Chains ---")
                
                for i, chain in enumerate(chains_by_length[length], 1):
                    print(f"Chain {i}: {' -> '.join(chain)}")
                    print(f"Length: {len(chain)}")
                    
                    # Show the actual donations
                    print("Donations:")
                    for j in range(len(chain) - 1):
                        if j == 0:  # First donation from altruistic donor
                            donor_id = chain[0]
                            _, recipient_id = self.pairs[chain[1]]
                            donor = self.altruistic_donors[donor_id]
                        else:  # Subsequent donations
                            donor_id, _ = self.pairs[chain[j]]
                            _, recipient_id = self.pairs[chain[j + 1]]
                            donor = self.donors[donor_id]
                        
                        recipient = self.recipients[recipient_id]
                        print(f"  {donor_id} ({donor.blood_type}) -> {recipient_id} ({recipient.blood_type})")
                    print()
        else:
            if filter_pair:
                print(f"No chains found involving {filter_pair}.")
            else:
                print("No chains found.")

def create_sample_data():
    """Create sample data for testing"""
    exchange = KidneyExchange(max_cycle_length=6, max_chain_length=4)
    
    # Create some donor-recipient pairs
    pairs_data = [
        # (pair_id, donor_data, recipient_data)
        ("P1", ("D1", "A", ["HLA-A1", "HLA-B7"], (40.7, -74.0)), 
              ("R1", "B", ["HLA-A2", "HLA-B8"], 30, (40.7, -74.0))),
        ("P2", ("D2", "B", ["HLA-A2", "HLA-B8"], (40.8, -74.1)), 
              ("R2", "A", ["HLA-A1", "HLA-B7"], 20, (40.8, -74.1))),
        ("P3", ("D3", "O", ["HLA-A3", "HLA-B9"], (40.9, -74.2)), 
              ("R3", "AB", ["HLA-A1", "HLA-B7"], 40, (40.9, -74.2))),
        ("P4", ("D4", "AB", ["HLA-A1", "HLA-B7"], (41.0, -74.3)), 
              ("R4", "O", ["HLA-A3", "HLA-B9"], 10, (41.0, -74.3))),
        ("P5", ("D5", "A", ["HLA-A2", "HLA-B8"], (40.6, -74.4)), 
              ("R5", "O", ["HLA-A1", "HLA-B7"], 25, (40.6, -74.4))),
        ("P6", ("D6", "B", ["HLA-A3", "HLA-B9"], (40.5, -74.5)), 
              ("R6", "AB", ["HLA-A2", "HLA-B8"], 35, (40.5, -74.5))),
    ]
    
    for pair_id, donor_data, recipient_data in pairs_data:
        donor = Person(donor_data[0], donor_data[1], donor_data[2], 0, donor_data[3])
        recipient = Person(recipient_data[0], recipient_data[1], recipient_data[2], 
                         recipient_data[3], recipient_data[4])
        exchange.add_pair(pair_id, donor, recipient)
    
    # Add an altruistic donor
    alt_donor = Person("AD1", "O", ["HLA-A1", "HLA-B7"], 0, (40.6, -73.9))
    exchange.add_altruistic_donor(alt_donor)
    
    return exchange

if __name__ == "__main__":
    # Create and run the exchange
    exchange = create_sample_data()
    exchange.run_exchange()