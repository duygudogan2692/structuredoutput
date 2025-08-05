from structured_output_tolocal import AgenticStructuredRetrieval
import asyncio
import json


async def main():
    """Main function to run the combined agentic structured retrieval"""
    try:
        print("Starting Combined Agentic Structured Retrieval for Product Reviews...")
        
        # Create the retrieval instance
        retrieval_system = AgenticStructuredRetrieval()
        
        # Query for all product review data
        query = "Extract all product reviews with product names, purchase dates, and customer reviews"
        
        print(f"Executing query: {query}")
        result = await retrieval_system.retrieve_and_extract_structured_data(query)
        
        # Handle the result
        if isinstance(result, dict) and "error" in result:
            print("Error occurred:")
            print(json.dumps(result, indent=2))
            return
        elif isinstance(result, list):
            print(f"Successfully extracted {len(result)} product reviews")
            
            # Display first few results
            print("\nFirst few results:")
            for i, item in enumerate(result[:3]):
                print(f"{i+1}. Product: {item.get('product_name', 'N/A')}")
                print(f"   Date: {item.get('purchase_date', 'N/A')}")
                print(f"   Review: {item.get('customer_review', 'N/A')[:100]}...")
                print()
            
            # Save to CSV
            if retrieval_system.save_to_csv(result):
                print("✓ Data successfully exported to combined_product_reviews.csv")
            else:
                print("✗ Failed to export to CSV")
                
            # Also save as JSON
            if retrieval_system.save_to_json(result):
                print("✓ Data also saved as JSON")
            else:
                print("✗ Failed to save JSON")
                
        else:
            print("Unexpected result format:")
            print("Result:", result)
            
    except Exception as e:
        print(f"Fatal error in main: {e}")
        print("\nDebug: Check your Azure services are properly configured")

# Run the combined system
if __name__ == "__main__":
    try:
        print("Starting script execution...")
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nOperation cancelled by user")
    except Exception as e:
        print(f"Fatal error: {e}")
        import traceback
        traceback.print_exc()

