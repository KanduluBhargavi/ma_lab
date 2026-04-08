import pandas as pd
import math
data = {
    'Outlook': ['Sunny','Sunny','Overcast','Rain','Rain','Rain',
                'Overcast','Sunny','Sunny','Rain','Sunny',
                'Overcast','Overcast','Rain'],
    
    'Temperature': ['Hot','Hot','Hot','Mild','Cool','Cool',
                    'Mild','Hot','Cool','Mild','Mild',
                    'Mild','Hot','Mild'],
    
    'Humidity': ['High','High','High','High','Normal','Normal',
                 'Normal','High','Normal','Normal','Normal',
                 'High','Normal','High'],
    
    'Wind': ['Weak','Strong','Weak','Weak','Weak','Strong',
             'Strong','Weak','Weak','Weak','Strong',
             'Strong','Weak','Strong'],
    
    'PlayTennis': ['No','No','Yes','Yes','Yes','No',
                   'Yes','No','Yes','Yes','Yes','Yes','Yes','No']
}

df = pd.DataFrame(data)

def entropy(target_col):
    values = target_col.value_counts()
    total = len(target_col)
    ent = 0
    
    for val in values:
        p = val / total
        ent -= p * math.log2(p)
    
    return ent

def information_gain(df, attribute, target='PlayTennis'):
    total_entropy = entropy(df[target])
    
    values = df[attribute].unique()
    weighted_entropy = 0
    
    for val in values:
        subset = df[df[attribute] == val]
        weight = len(subset) / len(df)
        weighted_entropy += weight * entropy(subset[target])
    
    return total_entropy - weighted_entropy

def id3(df, attributes, target='PlayTennis'):
    
    
    if len(df[target].unique()) == 1:
        return df[target].iloc[0]
    

    if len(attributes) == 0:
        return df[target].mode()[0]
    

    gains = [information_gain(df, attr, target) for attr in attributes]
    best_attr = attributes[gains.index(max(gains))]
    
    tree = {best_attr: {}}
    
    
    for val in df[best_attr].unique():
        subset = df[df[best_attr] == val]
        
        if subset.empty:
            tree[best_attr][val] = df[target].mode()[0]
        else:
            new_attrs = attributes.copy()
            new_attrs.remove(best_attr)
            tree[best_attr][val] = id3(subset, new_attrs, target)
    
    return tree


attributes = ['Outlook', 'Temperature', 'Humidity', 'Wind']
decision_tree = id3(df, attributes)


print("Decision Tree (ID3):")
print(decision_tree)