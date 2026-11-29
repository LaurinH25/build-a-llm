"""Step 6 with executed code: the retailer profit and the three "trick" questions.

Run:  python code_checks.py
Uses exact decimal arithmetic (no floating-point rounding) and rounds only the final amount.
"""

from decimal import Decimal as D, ROUND_HALF_UP, ROUND_FLOOR


def floor_units(x):
    return int(x.to_integral_value(rounding=ROUND_FLOOR))


print("=" * 70)
print("RETAILER PROFIT")
print("=" * 70)

bought = 1247
unit_cost = D("38.75")
list_price = D("64.90")
discount = D("0.12")
clearance_price = D("21.40")
shipping_per_unit = D("2.85")
fixed_costs = D("6730")

sold = floor_units(D("0.83") * bought)                # 83% sold, rounded down
returned = floor_units(D("0.07") * sold)              # 7% of sold returned, rounded down
unsold = bought - sold                                # not sold at full price -> clearance
sale_price = list_price * (1 - discount)              # price after 12% discount

purchase_cost = bought * unit_cost
revenue_sold = sold * sale_price
refunds = returned * sale_price                       # full refund of the price paid
revenue_unsold = unsold * clearance_price
shipping = bought * shipping_per_unit

profit = revenue_sold - refunds + revenue_unsold - purchase_cost - shipping - fixed_costs

print(f"Units bought:                {bought}")
print(f"Units sold (83%, floor):     {sold}    (0.83 x {bought} = {D('0.83') * bought})")
print(f"Units returned (7%, floor):  {returned}      (0.07 x {sold} = {D('0.07') * sold})")
print(f"Units unsold (clearance):    {unsold}")
print(f"Sale price after discount:   {list_price} x {1 - discount} = {sale_price}")
print()
print(f"+ Revenue from sold units:   {sold} x {sale_price} = {revenue_sold}")
print(f"- Refunds for returns:       {returned} x {sale_price} = {refunds}")
print(f"+ Revenue from unsold units: {unsold} x {clearance_price} = {revenue_unsold}")
print(f"- Purchase cost:             {bought} x {unit_cost} = {purchase_cost}")
print(f"- Shipping:                  {bought} x {shipping_per_unit} = {shipping}")
print(f"- Fixed costs:               {fixed_costs}")
print(f"= Profit (unrounded):        {profit}")
print(f"= FINAL PROFIT:              EUR {profit.quantize(D('0.01'), rounding=ROUND_HALF_UP)}")

alt_refunds = returned * list_price
alt_profit = profit + refunds - alt_refunds
print()
print("Note on interpretation: 'full refund' is read as the price the customer paid")
print(f"(after discount, {sale_price}). If refunds were made at the list price ({list_price}),")
print(f"the profit would be EUR {alt_profit.quantize(D('0.01'), rounding=ROUND_HALF_UP)}.")

print()
print("=" * 70)
print("TRICK QUESTIONS")
print("=" * 70)

a, b = D("9.11"), D("9.9")
print(f"Which is larger, 9.11 or 9.9?   -> {max(a, b)}   (9.9 = 9.90 > 9.11)")

word = "strawberry"
print(f"Number of r's in '{word}':   -> {word.count('r')}   "
      f"(positions: {[i + 1 for i, c in enumerate(word) if c == 'r']})")

word = "Ubiquitous"
third = word[::3]
print(f"Every third character of '{word}', starting with the first:  -> {third}   "
      f"(characters 1, 4, 7, 10: {', '.join(f'{i + 1}={word[i]}' for i in range(0, len(word), 3))})")
